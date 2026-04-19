from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import shutil
import uuid
from dotenv import load_dotenv
from google import genai
import json

# 1. LOAD ENV FIRST
load_dotenv()

# Verify keys exist
if not os.getenv("GROQ_API_KEY") or not os.getenv("TAVILY_API_KEY"):
    raise ValueError("❌ Missing API Keys. Please check your .env file.")

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
# REPLACE the old Tavily import with this one:
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = FastAPI(title="Meal-2-Dose AI API")

# 2. CORS MIDDLEWARE - CRITICAL for React Integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In development, allows your React app to connect
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SessionData:
    def __init__(self):
        self.vector_store = None
        self.chat_history = []

sessions = {}

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    response: str
    session_id: str

def get_agent_for_session(session_id: str):
    if session_id not in sessions:
        sessions[session_id] = SessionData()
    
    session = sessions[session_id]
    tools = [TavilySearch(max_results=3)]
    
    if session.vector_store:
        @tool
        def analyze_medical_report(query: str):
            """Useful for answering questions based on the uploaded patient medical report/PDF."""
            retriever = session.vector_store.as_retriever(search_kwargs={"k": 3})
            results = retriever.invoke(query)
            return "\n\n".join([doc.page_content for doc in results])
        tools.append(analyze_medical_report)

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    
    # System Prompt for your B.Tech Thesis Persona
    system_prompt = """You are an empathetic Diabetes Health Coach for 'Meal-2-Dose'.
    Guidelines:
    1. Look for HbA1c and Glucose values in reports.
    2. Suggest Indian-specific diabetic-friendly food (e.g., Poha, Roti, Dal) with low GI.
    3. DISCLAIMER: Always remind users you are an AI and they should consult a doctor.
    """
   # Inside get_agent_for_session(session_id: str)
    return create_react_agent(llm, tools, prompt=system_prompt) # Fixed parameter name

@app.post("/upload")
async def upload_report(session_id: str = Form(...), file: UploadFile = File(...)):
    try:
        temp_dir = "temp_uploads"
        os.makedirs(temp_dir, exist_ok=True)
        file_path = os.path.join(temp_dir, f"{uuid.uuid4()}_{file.filename}")
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
        chunks = text_splitter.split_documents(docs)
        
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        if session_id not in sessions:
            sessions[session_id] = SessionData()
            
        sessions[session_id].vector_store = Chroma.from_documents(chunks, embeddings)
        
        os.remove(file_path)
        return {"status": "success", "message": "Report analyzed successfully"}
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/reset")
async def reset_session(request: ChatRequest):
    if request.session_id in sessions:
        sessions[request.session_id].chat_history = []
        sessions[request.session_id].vector_store = None
        return {"status": "success", "message": "AI memory cleared."}
    return {"status": "error", "message": "Session not found."}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    agent = get_agent_for_session(request.session_id)
    session = sessions[request.session_id]
    
    history_for_brain = session.chat_history + [("user", request.message)]
    
    try:
        events = agent.stream({"messages": history_for_brain}, stream_mode="values")
        final_response = "I'm processing your request..."
        for event in events:
            if "messages" in event:
                final_response = event["messages"][-1].content

        session.chat_history.append(("user", request.message))
        session.chat_history.append(("assistant", final_response))
        
        return ChatResponse(response=final_response, session_id=request.session_id)
    except Exception as e:
        import traceback
        traceback.print_exc() # <--- THIS is the magic line that prints the red text
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "Meal-2-Dose AI Coach is live"}



@app.post("/analyze-food")
async def analyze_food(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        client = genai.Client() 
        
        # 1. Force the AI to act as a strict data extractor for your calculator
        prompt = """
        You are a clinical dietitian analyzing an Indian food image. Assume a standard single serving.
        You MUST respond with ONLY a raw, valid JSON object. Do not include markdown formatting, backticks, or any conversational text.
        Use exactly these keys:
        {
            "dish": "Name of the food",
            "carbs": estimated_grams_of_carbs_as_number,
            "protein": estimated_grams_of_protein_as_number,
            "fat": estimated_grams_of_fat_as_number,
            "sugar": estimated_grams_of_sugar_as_number,
            "verdict": "A 1-sentence dietary summary for a diabetic patient."
        }
        """
        
        # 2. Use the ONLY model available on your free tier
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=[
                prompt,
                genai.types.Part.from_bytes(data=image_data, mime_type=file.content_type)
            ]
        )
        
        # 3. Clean up the response and parse it into a Python dictionary
        clean_text = response.text.replace("```json", "").replace("```", "").strip()
        nutrition_data = json.loads(clean_text)
        
        # 4. Send the structured data back to React
        return {
            "status": "success", 
            "analysis": nutrition_data["verdict"],
            "dish": nutrition_data["dish"],
            "carbs": nutrition_data["carbs"],
            "protein": nutrition_data["protein"],
            "fat": nutrition_data["fat"],
            "sugar": nutrition_data["sugar"]
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc() 
        return {"status": "error", "message": str(e)}