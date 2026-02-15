import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
from traditional_rag import TraditionalRAG
from knowledge_graph import KnowledgeGraph
from tavily import TavilyClient

# Load environment variables
load_dotenv()

# Initialize OpenAI
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Page configuration
st.set_page_config(page_title="Hybrid RAG", page_icon="🤖", layout="wide")
st.title("🤖 Hybrid RAG")

# PDF file path
PDF_FILE = "apache-kafka-beginner-guide.pdf"

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'kg_system' not in st.session_state:
    st.session_state.kg_system = None
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'initialized' not in st.session_state:
    st.session_state.initialized = False

# Auto-initialize system on first run
if not st.session_state.initialized:
    if os.path.exists(PDF_FILE):
        with st.spinner("🔄 Processing PDF and initializing Hybrid RAG system..."):
            # Initialize RAG
            st.session_state.rag_system = TraditionalRAG(PDF_FILE)
            
            # Initialize Knowledge Graph
            st.session_state.kg_system = KnowledgeGraph(
                uri=os.getenv('NEO4J_URI'),
                username=os.getenv('NEO4J_USERNAME'),
                password=os.getenv('NEO4J_PASSWORD'),
                pdf_path=PDF_FILE
            )
            
            st.session_state.initialized = True
            st.success("✅ PDF processed successfully!")
    else:
        st.error(f"❌ PDF file '{PDF_FILE}' not found in the current directory!")
        st.stop()

# Sidebar
with st.sidebar:
    st.header("📄 PDF Document")
    st.info(f"Using: {PDF_FILE}")
    st.success("✅ System Ready")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about Apache Kafka..."):
    if not st.session_state.initialized:
        st.warning("Please initialize the system first using the sidebar button!")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            response_container = st.empty()
            
            # ALWAYS Query both RAG and KG
            response_container.info("🔍 Querying Traditional RAG (Vector Search)...")
            rag_results = []
            if st.session_state.rag_system:
                rag_results = st.session_state.rag_system.query(prompt)
                print(f"RAG returned {len(rag_results)} results")
            
            response_container.info("🕸️ Querying Knowledge Graph...")
            kg_results = []
            if st.session_state.kg_system:
                kg_results = st.session_state.kg_system.query(prompt)
                print(f"KG returned {len(kg_results)} results")
            
            # Combine results from both RAG and KG
            context = ""
            sources_used = []
            source_details = []
            
            if rag_results:
                sources_used.append("Vector Search")
                context += "**Vector Search Results:**\n"
                for idx, doc in enumerate(rag_results, 1):
                    context += f"- {doc['content'][:200]}...\n"
                    source_details.append(f"📄 Vector Search - Page {doc['metadata']['page']} ({doc['metadata']['type']})")
            
            if kg_results:
                sources_used.append("Knowledge Graph")
                context += "\n**Knowledge Graph Results:**\n"
                for idx, item in enumerate(kg_results, 1):
                    context += f"- {item['content'][:200]}...\n"
                    source_details.append(f"🕸️ Knowledge Graph - Page {item['page']} ({item['entity']} → {item.get('relation', 'RELATES_TO')} → {item.get('object', '')})")
            
            # Determine if we need web search
            use_web_search = False
            
            if not context:
                # No results from RAG or KG
                use_web_search = True
                response_container.warning("⚠️ No results found in RAG or Knowledge Graph. Performing web search...")
            else:
                # Check if retrieved context is relevant
                response_container.info("🤖 Checking relevance of retrieved context...")
                
                # Show what we're checking (for debugging)
                print(f"\n=== RELEVANCE CHECK ===")
                print(f"Query: {prompt}")
                print(f"Context preview: {context[:500]}...")
                
                relevance_check = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": """You are a relevance checker. Determine if the provided context contains ANY information that could help answer the user's question, even partially.
                        
Be LENIENT - if the context mentions related concepts, technologies, or topics, consider it RELEVANT.
Only mark as NOT_RELEVANT if the context is completely unrelated to the question topic.

Respond with only 'RELEVANT' or 'NOT_RELEVANT'."""},
                        {"role": "user", "content": f"Question: {prompt}\n\nContext: {context[:2000]}\n\nIs this context relevant to answer the question?"}
                    ],
                    temperature=0,
                    max_tokens=20
                )
                relevance = relevance_check.choices[0].message.content.strip().upper()
                print(f"Relevance check result: {relevance}")
                print(f"======================\n")
                
                if "NOT" in relevance or "IRRELEVANT" in relevance:
                    use_web_search = True
                    response_container.warning(f"⚠️ Retrieved context not relevant to query. Performing web search...")
                else:
                    response_container.success(f"✅ Got relevant results from Hybrid RAG: {', '.join(sources_used)}")
            
            # Web search fallback if needed
            if use_web_search:
                try:
                    tavily_client = TavilyClient(api_key=os.getenv('TAVILY_API_KEY'))
                    search_results = tavily_client.search(prompt, max_results=3)
                    
                    # Replace with web search results
                    sources_used = ["Web Search"]
                    source_details = []
                    context = "\n**Web Search Results:**\n"
                    
                    for idx, result in enumerate(search_results.get('results', []), 1):
                        context += f"- {result.get('content', '')[:200]}...\n"
                        source_details.append(f"🌐 Web Search - {result.get('url', 'N/A')}")
                    
                    print(f"Web search returned {len(search_results.get('results', []))} results")
                except Exception as e:
                    print(f"Web search error: {e}")
                    context += f"\n**Web search unavailable:** {str(e)}\n"
                    source_details.append(f"❌ Web search failed: {str(e)}")
            
            # Generate response with GPT-4o-mini
            response_container.info("🤖 Generating response with GPT-4o-mini...")
            messages = [
                {"role": "system", "content": "You are a helpful assistant. Use the provided context to answer questions accurately. If the context doesn't contain relevant information, say so clearly."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {prompt}"}
            ]
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.7
            )
            
            answer = response.choices[0].message.content
            
            # Clear status messages and show final answer
            response_container.empty()
            
            # Show source information with details
            if sources_used:
                st.info(f"📚 Sources: {', '.join(sources_used)}")
                with st.expander("📋 View Source Details"):
                    for detail in source_details:
                        st.text(detail)
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
