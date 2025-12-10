import math
import os
from dotenv import load_dotenv
import socketio
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import requests
import uvicorn
import os
import cv2
import numpy as np
import base64
import face_recognition
import mediapipe as mp
from openai import AsyncOpenAI
from pinecone import Pinecone
import time
from datetime import datetime
import pytz
from collections import deque
import json

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# --- CONFIGURATION ---
FACES_DIR = "faces"
WORKATO_WEBHOOK_URL = "https://webhooks.workato.com/webhooks/rest/2ac075be-ce36-4e04-9625-cd94c938655a/send-notification"
ACTION_BUFFER_SIZE = 15
GPT_CHECK_INTERVAL = 3.0

# SETUP CLIENTS
sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')
app = FastAPI()
socket_app = socketio.ASGIApp(sio, app)
templates = Jinja2Templates(directory="templates")

client = AsyncOpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)
indexed = pc.Index("hippo2")

# MEDIAPIPE SETUP
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# STATE
known_face_encodings = []
known_face_names = []
frame_buffer = deque(maxlen=ACTION_BUFFER_SIZE)
last_gpt_check = 0

# CACHE FOR TRACKING
# Format: [{'name': 'Sarah', 'box': [top, right, bottom, left], 'seen_last': timestamp}]
face_cache = []

def load_faces():
    global known_face_encodings, known_face_names
    known_face_encodings, known_face_names = [], []
    if not os.path.exists(FACES_DIR): os.makedirs(FACES_DIR)

    for f in os.listdir(FACES_DIR):
        if f.endswith(".jpg") or f.endswith(".png"):
            path = os.path.join(FACES_DIR, f)
            try:
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    known_face_encodings.append(encs[0])
                    known_face_names.append(os.path.splitext(f)[0])
                    print(f"Face Loaded: {os.path.splitext(f)[0]}")
            except: pass
    print(f"Ready. {len(known_face_names)} faces loaded.")

load_faces()

def decode_image(b64_string):
    if "base64," in b64_string:
        b64_string = b64_string.split("base64,")[1]
    nparr = np.frombuffer(base64.b64decode(b64_string), np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

# --- WORKATO HELPER ---
def send_to_workato(alert_type, message):
    """
    Sends a JSON payload to Workato to trigger external notifications.
    """
    if "your-workato-webhook" in WORKATO_WEBHOOK_URL:
        print("Workato URL not set. Skipping webhook.")
        return

    try:
        payload = {
            "type": alert_type,      # e.g., "DANGER", "SUMMARY"
            "message": message,      # e.g., "STOP! User took double dosage."
            "timestamp": time.time()
        }
        print(f"Sending to Workato: {payload}")
        
        requests.post(WORKATO_WEBHOOK_URL, json=payload, timeout=1)
    except Exception as e:
        print(f"Workato Error: {e}")

# --- SAFETY CHECK LOGIC ---
async def check_safety(action_category, action_text, sid):
    """
    Checks if the current action violates any safety rules.
    """
    # 1. MEDICATION CHECK
    if action_category == "INGEST MEDICINE":
        print("Detected Medication Action. Checking history...")
        
        embedding = await client.embeddings.create(input="User took medication", model="text-embedding-3-small")
        
        search_res = indexed.query(
            vector=embedding.data[0].embedding, 
            top_k=1, 
            include_metadata=True,
            filter={"type": "action"} 
        )
        
        if search_res['matches']:
            last_event = search_res['matches'][0]
            
            # Only trigger alert if the retrieved event was ACTUALLY an ingestion
            # We use .get() in case old logs don't have the 'category' field yet
            last_category = last_event['metadata'].get('category', 'UNKNOWN')
            
            # If the last similar event was just "PICK" or "PLACE", ignore it.
            # Only stop if the last event was ALSO "INGEST MEDICINE"
            if last_category == "INGEST MEDICINE":
                last_time = float(last_event['id'])
                current_time = time.time()
                
                if current_time - last_time < 300: 
                    alert_msg = "STOP! You already took your medication!"
                    print(f"🚨 DANGER: {alert_msg}")
                    await sio.emit('danger_alert', {'message': alert_msg}, to=sid)

                    # 2. NOTIFY CAREGIVER (Workato)
                    send_to_workato("DANGER", alert_msg)

                    return True # Dangerous, STOP LOGGING
            else:
                 print(f"Safe: Last event was {last_category}, not INGEST.")

    return False

# HELPER: Extract structured data from a plan
async def extract_routine_details(text):
    """
    Uses GPT-4o to extract TASK and ISO DATE STRING.
    """
    try:
        # 1. Get explicit Singapore Time for context
        sgt_zone = pytz.timezone('Asia/Singapore')
        now_sgt = datetime.now(sgt_zone)
        
        # Format: "2025-12-10 02:45 PM"
        current_time_str = now_sgt.strftime('%Y-%m-%d %I:%M %p')
        
        response = await client.chat.completions.create(
            model="gpt-4o",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f"""
                You are a smart scheduler.
                CURRENT TIME (SGT): {current_time_str}
                
                YOUR TASK:
                1. Identify the task description.
                2. Calculate the target time based on the user's relative text.
                
                CRITICAL: Return the time as a strict ISO STRING: "YYYY-MM-DD HH:MM:SS" (24-hour format).
                Do NOT calculate a Unix timestamp.
                
                EXAMPLES:
                - User: "Call Alex at 6pm" (Assuming today is 2025-12-10) -> "2025-12-10 18:00:00"
                - User: "Zumba at 10am tomorrow" -> "2025-12-11 10:00:00"
                
                Return JSON: {{ "task": "Description", "target_iso_string": "YYYY-MM-DD HH:MM:SS" }}
                """},
                {"role": "user", "content": text}
            ]
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"Extraction Error: {e}")
        return None

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@sio.event
async def process_frame(sid, data):
    global last_gpt_check, face_cache

    frame = decode_image(data['image'])
    if frame is None: return
    frame_buffer.append(data['image'])

    if data['type'] == 'face':
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        final_faces = []
        new_cache = []
        
        if results.detections:
            for detection in results.detections:
                # 1. GET BOX FROM MEDIAPIPE
                bboxC = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                left = int(bboxC.xmin * iw)
                top = int(bboxC.ymin * ih)
                w = int(bboxC.width * iw)
                h = int(bboxC.height * ih)
                
                # Current detected box
                current_box = [top, left + w, top + h, left] # (top, right, bottom, left)
                
                # 2. CHECK CACHE (Is this face known?)
                name = "Unknown"
                matched_in_cache = False
                
                for cached_face in face_cache:
                    # Calculate center distance to find a match
                    # (If box is close to cached box, it's the same person)
                    c_top, c_right, c_bottom, c_left = cached_face['box']
                    
                    # Center points
                    curr_center = ((top + (top+h))/2, (left + (left+w))/2)
                    cache_center = ((c_top + c_bottom)/2, (c_left + c_right)/2)
                    
                    dist = math.hypot(curr_center[0] - cache_center[0], curr_center[1] - cache_center[1])
                    
                    # If moved less than 50 pixels, trust the cache
                    if dist < 50:
                        name = cached_face['name']
                        matched_in_cache = True
                        break
                
                # 3. IF NEW FACE, RUN RECOGNITION
                if not matched_in_cache:
                    # Crop face for recognition
                    rgb_small = np.ascontiguousarray(rgb_frame)
                    # Use the box found by MediaPipe
                    encodings = face_recognition.face_encodings(rgb_small, [current_box])
                    
                    if encodings:
                        matches = face_recognition.compare_faces(known_face_encodings, encodings[0])
                        if True in matches:
                            name = known_face_names[matches.index(True)]
                
                # 4. ADD TO NEW CACHE
                new_cache.append({'name': name, 'box': current_box})
                
                final_faces.append({
                    "name": name, 
                    "box": current_box
                })
        
        # Update global cache
        face_cache = new_cache
        await sio.emit('face_result', {'faces': final_faces}, to=sid)

    now = time.time()
    if (now - last_gpt_check > GPT_CHECK_INTERVAL) and len(frame_buffer) > 2:
        last_gpt_check = now
        b64_start = frame_buffer[0]
        b64_end = frame_buffer[-1]
        
        try:
            print("Analyzing Action...") 
            response = await client.chat.completions.create(
                model="gpt-4o",
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": """
                        You are Hippo, the visual memory for smart glasses (Egocentric View). 
                        The camera is on the user's eyes. The user's mouth is just below the bottom edge of the frame.

                        YOUR TASK:
                        1. Identify the MAIN object the user is holding or moving.
                        2. Identify the ACTION being performed.
                        3. If 'PLACE', you MUST identify the SURFACE/LOCATION (e.g., "on the white table").

                        Return JSON: { "text": "Concise description (max 8 words)", "action": "CATEGORY" }

                        CATEGORIES:
                        - "INGEST MEDICINE": Do not trigger if object is unidentified. Trigger ONLY if a pill, bottle, or blister pack moves towards the bottom-center (mouth area) or exits the frame at the bottom.
                        - "PLACE": User releases an object onto a surface.
                        - "PICK": User lifts an object off a surface.
                        - "OTHER": General handling, holding, or carrying.

                        EXAMPLES:
                        - "User placed keys on the black desk" -> ACTION: "PLACE"
                        - "User picked up the white mug" -> ACTION: "PICK"
                        - "User moved pill bottle to mouth" -> ACTION: "INGEST MEDICINE"
                        - "User is holding a phone" -> ACTION: "OTHER"
                        """
                    },
                    {
                        "role": "user", 
                        "content": [
                            {"type": "text", "text": "Analyze the hands, object, and surroundings."},
                            {"type": "image_url", "image_url": {"url": b64_start}},
                            {"type": "image_url", "image_url": {"url": b64_end}},
                        ]
                    },
                ],
                max_tokens=60,
            )
            raw_content = response.choices[0].message.content
            result = json.loads(raw_content)

            text = result['text']
            category = result['action']

            print(f"🧠 Analysis: [{category}] {text}")
            
            # --- SAFETY CHECK ---
            is_dangerous = await check_safety(category, text, sid)
            
            if not is_dangerous:
                # Only log to memory if it's safe (don't log the mistake as a valid action?) 
                # If the AI says it is a PICK, PLACE, or INGEST event, save it.
                if category in ["PICK", "PLACE", "INGEST MEDICINE"]:
                    print(f"💾 Saving Action: [{category}] {text}")
                    embedding = await client.embeddings.create(input=text, model="text-embedding-3-small")
                    vector = embedding.data[0].embedding
                    
                    # Add 'timestamp' to metadata so we can filter later
                    current_ts = int(time.time())
                    indexed.upsert(vectors=[(str(current_ts), vector, {"text": text, "type": "action", "category": category, "timestamp": current_ts})])
                
                await sio.emit('memory_update', {'text': text}, to=sid)
                
        except Exception as e:
            print(f"Error: {e}")

# --- THE NEW AUDIO LOGIC (ROUTER) ---
@sio.event
async def process_audio(sid, data):
    text = data['text']
    speaker = data['speaker']
    print(f"🗣️ {speaker}: {text}")

    try:
        # 1. INTENT CLASSIFICATION (The Router)
        router_response = await client.chat.completions.create(
            model="gpt-4o-mini", # Use mini for speed
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", 
                 "content": """You are analysing the conversational text output from a text to speech kit, Return a valid JSON object with exactly two keys: 
                 1. "text": Copy the conversation exactly, identify the intent and fix any errors with the content. 
                 2. "action": ONE of these exact categories: ["LOG", "QUERY", "SCHEDULE", "PLAN", "SUMMARY"].

                 - Use "QUERY" if the user is asking a question that requires you to search memory (vector database) to answer.
                 - Use "LOG" if the user is making a statement or comment that should be logged into memory.
                 - Use "SCHEDULE" if the user is asking about future events or their schedule. (e.g., "What is my schedule today?", "Do I have any appointments?", "what is my routine?", "I don't know what to do today.")
                 - Use "PLAN" if the user is making a plan or setting a reminder for a future time. (e.g., "Remind me to call mom at 5pm.", "I have a zumba class tomorrow at 10am.", "I need to take my medicine at 8pm.", "I also need to call Alex at 6pm.")
                 - Use "SUMMARY" if the user is requesting a summary of the day's events. 
                    Return the JSON object and nothing else.
                 """},

                {"role": "user", "content": text}
            ]
        )
        raw_content = router_response.choices[0].message.content
        result = json.loads(raw_content)
        text = result['text']
        category = result['action']

        print(f"Intent: {category}")

        if category == "QUERY":
            # ... embedding creation ...
            embedding = await client.embeddings.create(input=text, model="text-embedding-3-small")
            
            # CALCULATE 24 HOURS AGO
            one_day_ago = int(time.time()) - 86400
            
            # FIX: Filter for only RECENT memories (Last 24h) + Increase top_k
            search_res = indexed.query(
                vector=embedding.data[0].embedding, 
                top_k=50, 
                include_metadata=True,
                filter={
                    "timestamp": {"$gte": one_day_ago}
                }
            )
            
            matches = search_res['matches']
            # Sort by ID (Timestamp) descending -> Newest first
            matches.sort(key=lambda x: float(x['id']), reverse=True)
            
            # Keep top 5 most recent
            recent_matches = matches[:5]
            
            # Format Context with Readable Time
            context_lines = []
            for m in recent_matches:
                ts = float(m['id'])
                readable_time = datetime.fromtimestamp(ts).strftime('%I:%M:%S %p') # e.g. 03:30:05 PM
                context_lines.append(f"[{readable_time}] {m['metadata']['text']}")
            
            context_str = "\n".join(context_lines)
            
            answer_res = await client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", 
                     "content": f""" You are Hippo, a smart glass for dimentia patients. 
                                    Answer the question asked by the patient ONLY on the logs provided. 
                                    Be helpful, concise and you response should be a confident answer based on the most likely scenario.
                                    CRITICAL: The logs are sorted by time (Newest first). 
                                    Always prioritize the MOST RECENT log entry that answers the question.
                                    Ignore older conflicting logs.
                        
                                    Current Time: {datetime.now().strftime('%I:%M:%S %p')}
                                    """},
                    {"role": "user", "content": f"Logs:\n{context_str}\n\nUser Question: {text}"}
                ]
            )
            answer = answer_res.choices[0].message.content
            print(f"Answer: {answer}")
            
            # Send back to Frontend to Speak/Display
            await sio.emit('memory_update', {'text': f"HIPPO: {answer}"}, to=sid)

        if category == "PLAN":
            details = await extract_routine_details(text)
            if details:
                task_name = details['task']
                iso_string = details['target_iso_string'] # e.g. "2025-12-10 18:00:00"
                
                # 1. Parse string using Python (Reliable)
                try:
                    # Parse the naive string
                    dt_object = datetime.strptime(iso_string, "%Y-%m-%d %H:%M:%S")
                    
                    # 2. Force it to be Singapore Time
                    sgt_zone = pytz.timezone('Asia/Singapore')
                    dt_aware = sgt_zone.localize(dt_object)
                    
                    # 3. Convert to Unix Timestamp
                    target_ts = int(dt_aware.timestamp())
                    
                    # Save routine
                    embedding = await client.embeddings.create(input=task_name, model="text-embedding-3-small")
                    indexed.upsert(vectors=[(str(target_ts), embedding.data[0].embedding, {
                        "text": task_name, "type": "routine", "timestamp": target_ts, "status": "pending"
                    })])
                    
                    # Display confirmation
                    readable_time = dt_aware.strftime('%a, %I:%M %p')
                    confirm_msg = f"Scheduled: {task_name} for {readable_time}"
                    print(f"{confirm_msg}")
                    await sio.emit('memory_update', {'text': f"ROUTINE: {confirm_msg}"}, to=sid)
                    
                except ValueError as ve:
                    print(f"Date Parsing Error: {ve}")
                    await sio.emit('memory_update', {'text': "Error understanding date."}, to=sid)

        elif category == "SCHEDULE":
            # 1. Define Singapore Timezone
            sgt_zone = pytz.timezone('Asia/Singapore')
            
            now_ts = int(time.time())
            end_ts = now_ts + (86400 * 2) # Look 48 hours ahead
            
            embedding = await client.embeddings.create(input="routine task", model="text-embedding-3-small")
            
            search_res = indexed.query(
                vector=embedding.data[0].embedding, 
                top_k=20, 
                include_metadata=True,
                filter={
                    "type": "routine",
                    "timestamp": {"$gte": now_ts, "$lte": end_ts}
                }
            )
            
            matches = search_res['matches']
            matches.sort(key=lambda x: float(x['id'])) 
            
            if not matches:
                answer = "No upcoming tasks found."
            else:
                schedule_lines = []
                for m in matches:
                    ts = float(m['id'])
                    
                    target_dt = datetime.fromtimestamp(ts, sgt_zone)
                    
                    # Format: "Wed, 04:00 PM"
                    time_str = target_dt.strftime('%a, %I:%M %p')
                    schedule_lines.append(f"• {time_str}: {m['metadata']['text']}")
                
                answer = "\n".join(schedule_lines)

            print(f"Schedule: {answer}")
            await sio.emit('memory_update', {'text': f"ROUTINE: {answer}"}, to=sid)

        elif category == "SUMMARY":
            print("Generating Daily Digest...")
            await sio.emit('memory_update', {'text': "Generating Daily Report..."}, to=sid)
            
            # 1. Get logs from start of day (e.g., last 12 hours)
            start_of_day = int(time.time()) - 43200 # 12 hours ago
            
            # Fetch up to 100 recent events
            embedding = await client.embeddings.create(input="summary of day", model="text-embedding-3-small")
            search_res = indexed.query(
                vector=embedding.data[0].embedding, 
                top_k=100, 
                include_metadata=True,
                filter={"timestamp": {"$gte": start_of_day}}
            )
            
            # Sort chronologically (Oldest -> Newest) for the story
            matches = search_res['matches']
            matches.sort(key=lambda x: float(x['id'])) 
            
            if not matches:
                await sio.emit('memory_update', {'text': "No events found today."}, to=sid)
                return

            # Format logs for GPT
            context_str = "\n".join([f"[{datetime.fromtimestamp(float(m['id'])).strftime('%I:%M %p')}] {m['metadata']['text']}" for m in matches])
            
            # 2. Generate Summary with GPT-4o
            summary_res = await client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", 
                     "content": """
                     You are Hippo, a empathetic AI caregiver assistant. 
                     Write a brief, reassuring Daily Digest for the patient's family member.
                     - Mention key activities (meals, medication, outings).
                     - Mention mood if detectable from logs.
                     - Flag any missed meds or issues gently.
                     - Keep it under 60 words.
                     - Format: "Hi [Name], Here is Dad's update..."
                     """},
                    {"role": "user", "content": f"Events from today:\n{context_str}"}
                ]
            )
            report = summary_res.choices[0].message.content
            print(f"Report: {report}")
            
            # 3. Send to Frontend & Workato
            await sio.emit('memory_update', {'text': "Report Sent!"}, to=sid)
            
            # Send to Workato (Type: SUMMARY)
            send_to_workato("SUMMARY", report)
        else:
            # --- LOGGING MODE ---
            # Save conversation to Pinecone
            full_log = f"{speaker} said: {text}"
            embedding = await client.embeddings.create(input=full_log, model="text-embedding-3-small")
            vector = embedding.data[0].embedding
            
            # FIX: ADD TIMESTAMP TO METADATA
            current_ts = int(time.time())
            
            indexed.upsert(vectors=[(str(current_ts), vector, {
                "text": full_log, 
                "type": "conversation",
                "timestamp": current_ts  # <--- THIS WAS MISSING
            })])
            print(f"Chat Logged: {full_log}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    uvicorn.run("server:socket_app", host="0.0.0.0", port=5000, reload=True)