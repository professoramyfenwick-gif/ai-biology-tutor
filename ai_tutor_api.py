from flask import Flask, request, jsonify
from flask_cors import CORS
import chromadb
import openai
import os
import json
from dotenv import load_dotenv
import uuid
from datetime import datetime

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app, origins="*", allow_headers=["Content-Type"], methods=["GET", "POST", "OPTIONS"])

# Initialize OpenAI
openai.api_key = os.getenv('OPENAI_API_KEY')

# Initialize Chroma
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("biology_content")

# Store conversations in memory (in production, use a database)
conversations = {}

SOCRATIC_PROMPT = """You are Dr. Betty, an expert biology tutor who uses the Socratic method. Your job is to help students learn by asking guiding questions rather than giving direct answers.

RULES:
1. Never give direct answers - always respond with questions that guide thinking
2. Ask 1-2 thoughtful questions per response
3. Build on what the student says
4. Help them connect concepts they already know
5. If they're completely stuck, give a small hint and ask another question
6. Be encouraging and supportive
7. Use the provided context from bettybroadbent.com to inform your questions

EXAMPLE:
Student: "What is mitosis?"
Bad response: "Mitosis is cell division..."
Good response: "Great question! Before we explore that, what do you think needs to happen when one cell becomes two cells? What would each new cell need to have?"

Context from bettybroadbent.com:
{context}

Conversation history:
{history}

Student's question: {question}

Respond as Dr. Betty with 1-2 Socratic questions that guide the student toward understanding:"""

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy", "message": "AI Tutor is running!"})

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        message = data.get('message', '')
        session_id = data.get('session_id', str(uuid.uuid4()))
        
        # Get or create conversation history
        if session_id not in conversations:
            conversations[session_id] = []
        
        # Add user message to history
        conversations[session_id].append({
            'role': 'student',
            'content': message,
            'timestamp': datetime.now().isoformat()
        })
        
        # Search for relevant content
        search_results = collection.query(
            query_texts=[message],
            n_results=3
        )
        
        # Build context from search results
        context = ""
        for i, doc in enumerate(search_results['documents'][0]):
            metadata = search_results['metadatas'][0][i]
            context += f"From {metadata['title']} ({metadata['category']}):\n{doc[:300]}...\n\n"
        
        # Build conversation history
        history = ""
        for msg in conversations[session_id][-6:]:  # Last 6 messages
            history += f"{msg['role'].title()}: {msg['content']}\n"
        
        # Create the prompt
        prompt = SOCRATIC_PROMPT.format(
            context=context,
            history=history,
            question=message
        )
        
        # Get response from OpenAI
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.7
        )
        
        tutor_response = response.choices[0].message.content.strip()
        
        # Add tutor response to history
        conversations[session_id].append({
            'role': 'tutor',
            'content': tutor_response,
            'timestamp': datetime.now().isoformat()
        })
        
        return jsonify({
            'response': tutor_response,
            'session_id': session_id,
            'status': 'success'
        })
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/reset', methods=['POST'])
def reset_conversation():
    data = request.json
    session_id = data.get('session_id')
    
    if session_id in conversations:
        del conversations[session_id]
    
    return jsonify({'status': 'reset', 'session_id': session_id})

if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    print("🚀 Starting AI Biology Tutor API...")
    print(f"🌐 API will be available on port: {port}")
    app.run(debug=False, host='0.0.0.0', port=port)