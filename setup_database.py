import chromadb
from chromadb.config import Settings
import json
import os
from sentence_transformers import SentenceTransformer
import openai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def setup_chroma_database():
    print("🔧 Setting up Chroma database...")
    
    # Initialize Chroma client
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Create or get collection
    try:
        collection = client.delete_collection("biology_content")
        print("🗑️ Deleted existing collection")
    except:
        pass
    
    collection = client.create_collection("biology_content")
    print("📚 Created new collection")
    
    # Load scraped content
    with open('scraped_content.json', 'r', encoding='utf-8') as f:
        content_data = json.load(f)
    
    print(f"📖 Loaded {len(content_data)} pages")
    
    # Process content into chunks
    documents = []
    metadatas = []
    ids = []
    
    for idx, page in enumerate(content_data):
        # Split content into chunks of ~500 words
        words = page['content'].split()
        chunk_size = 500
        
        for chunk_idx, i in enumerate(range(0, len(words), chunk_size)):
            chunk = ' '.join(words[i:i+chunk_size])
            
            documents.append(chunk)
            metadatas.append({
                'url': page['url'],
                'title': page['title'],
                'category': page['category'],
                'chunk_index': chunk_idx
            })
            ids.append(f"page_{idx}_chunk_{chunk_idx}")
    
    print(f"📝 Created {len(documents)} content chunks")
    
    # Add to database in batches
    batch_size = 100
    for i in range(0, len(documents), batch_size):
        end_idx = min(i + batch_size, len(documents))
        batch_docs = documents[i:end_idx]
        batch_metadata = metadatas[i:end_idx]
        batch_ids = ids[i:end_idx]
        
        collection.add(
            documents=batch_docs,
            metadatas=batch_metadata,
            ids=batch_ids
        )
        
        print(f"✅ Added batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
    
    print("🎉 Database setup complete!")
    
    # Test the database
    test_query = "What is a cell?"
    results = collection.query(query_texts=[test_query], n_results=3)
    
    print(f"\n🧪 Test query: '{test_query}'")
    print(f"📊 Found {len(results['documents'][0])} relevant results")
    
    return collection

if __name__ == "__main__":
    # Install sentence transformers first
    os.system("pip install sentence-transformers")
    setup_chroma_database()