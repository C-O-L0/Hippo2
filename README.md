# Hippo2 — Real-Time Face Recognition & Action Detection System for those with Dementia

Hippo2 is a real-time video streaming application that detects faces using MediaPipe, recognizes known individuals, and intelligently triggers actions based on detected activities. It integrates with OpenAI's GPT for natural language action processing and Pinecone for vector-based action indexing.

## Features

- **Real-Time Face Detection**: Uses MediaPipe for fast, accurate face detection in video streams
- **Face Recognition**: Compares detected faces against a database of known face encodings
- **Action Detection**: Analyzes video frames to detect and classify user actions
- **AI-Powered Reasoning**: Uses OpenAI GPT to interpret detected actions and determine responses
- **Vector Indexing**: Stores and retrieves action patterns using Pinecone vector database
- **WebSocket Support**: Real-time bidirectional communication with connected clients
- **Web Interface**: Interactive HTML-based dashboard for monitoring and control

## System Requirements

- **Python**: 3.8 or higher
- **Camera/Webcam**: Required for real-time video input
- **Internet Connection**: Required for OpenAI and Pinecone API calls

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/hippo2.git
cd hippo2
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

**On Windows:**

```bash
venv\Scripts\activate
```

**On macOS/Linux:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key dependencies:**

- `fastapi` — Web framework
- `uvicorn` — ASGI server
- `python-socketio` — WebSocket support
- `opencv-python` — Video processing
- `face-recognition` — Face encoding and comparison
- `mediapipe` — Face detection
- `openai` — GPT integration
- `pinecone-client` — Vector database
- `python-dotenv` — Environment variable management
- `aiofiles` — Async file operations

### 4. Set Up Environment Variables

Create a `.env` file in the project root with the following keys:

```env
OPENAI_API_KEY=your_openai_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
```

**How to get API keys:**

- **OpenAI API Key**: Visit [platform.openai.com](https://platform.openai.com) → API keys → Create new secret key
- **Pinecone API Key**: Visit [console.pinecone.io](https://console.pinecone.io) → API keys → Copy your key

### 5. Prepare Face Database

1. Create a `faces/` directory in the project root if it doesn't exist
2. Add `.jpg` or `.png` images of known individuals in subdirectories:

```
faces/
├── john_doe/
│   ├── photo1.jpg
│   └── photo2.jpg
├── jane_smith/
│   ├── photo1.jpg
│   └── photo2.jpg
└── alice_johnson/
    └── photo1.jpg
```

Each subdirectory name becomes the identity label for that person.

## Running Hippo2

### Start the Server

```bash
python server.py
```

The server will start on `http://localhost:5000` by default.

### Access the Web Interface

Open your browser and navigate to:

```
http://localhost:5000
```

### WebSocket Connection

The application uses WebSocket to stream video frames and receive real-time action updates:

- **Endpoint**: `ws://localhost:5000/socket.io`
- **Namespace**: `socket.io`

## Configuration

### Server Settings (in `server.py`)

- **FACES_DIR**: Directory containing known face images (default: `faces/`)
- **ACTION_BUFFER_SIZE**: Number of recent actions to keep in memory (default: `15`)
- **GPT_CHECK_INTERVAL**: Interval (seconds) between GPT action evaluations (default: `3.0`)
- **WORKATO_WEBHOOK_URL**: External webhook for triggering external actions (optional)

### WebSocket: `/socket.io`

Handles real-time video streaming and action notifications.

```javascript
const socket = io("http://localhost:8000");

socket.on("frame_processed", (data) => {
  console.log("Detected faces:", data.faces);
  console.log("Detected actions:", data.actions);
});

socket.emit("send_frame", frameData);
```

## Workflow

1. **Video Capture**: Video frames are captured from the camera
2. **Face Detection**: MediaPipe detects faces in each frame
3. **Face Recognition**: Detected faces are compared against known encodings
4. **Action Analysis**: GPT analyzes detected activities from the video context
5. **Action Storage**: Relevant actions are indexed in Pinecone for future reference
6. **Response Triggering**: External actions (webhooks) are triggered based on detected patterns
7. **Real-Time Updates**: WebSocket sends detected faces and actions to the client

## Project Structure

```
hippo2/
├── server.py              # Main application server
├── .env                   # API keys (do not commit)
├── .gitignore             # Git ignore rules
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── faces/                 # Directory for known face images
│   └── [person_name]/
│       └── [photos]
└── templates/
    └── index.html         # Web dashboard
```

## Dependencies

Install with:

```bash
pip install fastapi uvicorn python-socketio opencv-python face-recognition mediapipe openai pinecone-client python-dotenv aiofiles
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

### v1.0.0 (Current)

- Real-time face detection and recognition
- Action detection with GPT integration
- WebSocket support for live streaming
- Pinecone vector indexing for actions
- Web dashboard interface

---

**Last Updated**: December 2025  
**Version**: 1.0.0
