# sys is used to interact with Python's system-level functionality.
import sys

# os allows us to work with environment variables such as API keys.
import os

# load_dotenv loads variables from a .env file into the environment.
from dotenv import load_dotenv


# Load the variables stored inside the .env file.
# For example:
# GROQ_API_KEY=your_api_key
load_dotenv()


# ---------------------------------------------------------
# Fix SQLite compatibility issue
# ---------------------------------------------------------

try:
    # Try to import pysqlite3.
    # pysqlite3 is an alternative implementation of SQLite.
    __import__("pysqlite3")

    # Replace Python's default sqlite3 module with pysqlite3.
    # This can help ChromaDB work properly in some environments.
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

except ImportError:
    # If pysqlite3 is not installed, simply continue
    # using the normal sqlite3 module.
    pass


# ---------------------------------------------------------
# NLTK setup
# ---------------------------------------------------------

# NLTK is a Python library used for Natural Language Processing.
import nltk


# Download the NLP resources required by some document-processing
# libraries used in this project.
nltk.download("punkt")                             # Helps split text into sentences/words
nltk.download("punkt_tab")                         # Additional data used by newer Punkt tokenizers
nltk.download("averaged_perceptron_tagger_eng")    # Helps identify parts of speech such as noun, verb, adjective
# NLTK because the document-processing libraries used by UnstructuredURLLoader may require NLTK resources for text tokenization and linguistic processing.

# ---------------------------------------------------------
# Import required libraries
# ---------------------------------------------------------

# uuid4 generates unique IDs.
# We use it to give every document chunk a unique ID
# before storing it in ChromaDB.
from uuid import uuid4

# Path makes it easier to work with file and folder paths.
from pathlib import Path


# RetrievalQAWithSourcesChain:
# This LangChain chain retrieves relevant documents and
# asks the LLM to generate an answer using those documents.
from langchain_classic.chains import RetrievalQAWithSourcesChain


# UnstructuredURLLoader:
# Used to load/extract text from external website URLs.
from langchain_community.document_loaders import UnstructuredURLLoader


# RecursiveCharacterTextSplitter:
# Divides large documents into smaller chunks.
# Smaller chunks make it easier to perform semantic search.
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Chroma:
# ChromaDB is our vector database.
# It stores the embeddings of our document chunks
# and allows us to retrieve similar chunks later.
from langchain_chroma import Chroma


# ChatGroq:
# Allows LangChain to communicate with a Groq-hosted LLM.
from langchain_groq import ChatGroq


# HuggingFaceEmbeddings:
# Converts text into numerical vectors called embeddings.
from langchain_huggingface.embeddings import HuggingFaceEmbeddings


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

# Maximum size of each text chunk.
CHUNK_SIZE = 1000


# Hugging Face embedding model.
# all-MiniLM-L6-v2 converts text into numerical vectors
# that can be compared for semantic similarity.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# Location where the ChromaDB vector store will be stored.
# Path(__file__).parent means the folder containing this Python file.
VECTORSTORE_DIR = Path(__file__).parent / "resources/vectorstore"


# Name of the collection inside ChromaDB.
# A collection is similar to a table/group where our documents
# and their embeddings are stored.
COLLECTION_NAME = "real_estate"


# LLM model that will generate the final answer.
GROQ_MODEL = "openai/gpt-oss-20b"


# ---------------------------------------------------------
# Global variables
# ---------------------------------------------------------

# Initially, no LLM has been created.
# We will initialize it later inside initialize_components().
llm = None


# Initially, no vector database has been created.
# We will initialize it later inside initialize_components().
vector_store = None


# ---------------------------------------------------------
# Initialize LLM and Vector Database
# ---------------------------------------------------------

def initialize_components():
    """
    Creates and initializes the LLM and ChromaDB vector store.

    This function is called before processing URLs.
    """

    # We are modifying the global variables defined above.
    global llm, vector_store


    # -----------------------------------------------------
    # Initialize the LLM
    # -----------------------------------------------------

    # If llm is None, it means the LLM has not been initialized yet.
    if llm is None:

        try:
            # Import Streamlit inside the function.
            import streamlit as st

            # Try to get the Groq API key from Streamlit secrets.
            # This is useful when deploying the application.
            groq_api_key = st.secrets["GROQ_API_KEY"]

        except Exception:
            # If Streamlit secrets are unavailable,
            # try getting the API key from the .env/environment variables.
            groq_api_key = os.getenv("GROQ_API_KEY")


        # If no API key was found, stop the program
        # and show an error.
        if not groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")


        # Store the API key as an environment variable.
        # ChatGroq can then use this key to authenticate requests.
        os.environ["GROQ_API_KEY"] = groq_api_key


        # Create the Groq LLM.
        llm = ChatGroq(
            model=GROQ_MODEL,

            # temperature=0 means we want more consistent,
            # less random answers.
            temperature=0,

            # Maximum number of tokens in the generated response.
            max_tokens=500
        )


    # -----------------------------------------------------
    # Initialize ChromaDB
    # -----------------------------------------------------

    # If vector_store is None, the vector database
    # has not been initialized yet.
    if vector_store is None:

        # Create the Hugging Face embedding model.
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,

            # Allow the model to use remote/custom code if required.
            model_kwargs={"trust_remote_code": True}
        )


        # Create the ChromaDB vector store.
        vector_store = Chroma(
            # Name of our ChromaDB collection.
            collection_name=COLLECTION_NAME,

            # Tell ChromaDB which embedding model to use.
            # Chroma will use this to convert text into vectors.
            embedding_function=ef,

            # Location where the vector database is persisted.
            # Since I configured a persist_directory, the ChromaDB data is persisted locally under the resources/vectorstore directory.(means on disk)
            persist_directory=str(VECTORSTORE_DIR)
        )


# ---------------------------------------------------------
# Process the URLs
# ---------------------------------------------------------

def process_urls(urls):
    """
    Loads data from the provided URLs,
    splits the data into chunks,
    creates embeddings,
    and stores the chunks in ChromaDB.
    """

    # yield sends a status message back to the Streamlit app.
    # This allows the UI to show the progress to the user.
    yield "Initializing Components"


    # Initialize the LLM and ChromaDB.
    initialize_components()


    # Tell ChromaDB to remove the previous collection data.
    # This ensures that we start with fresh URLs.
    yield "Resetting vector store...✅"
    vector_store.reset_collection()


    # -----------------------------------------------------
    # Load data from websites
    # -----------------------------------------------------

    yield "Loading data...✅"


    # Create a URL loader.
    # UnstructuredURLLoader extracts readable content
    # from the provided websites.
    loader = UnstructuredURLLoader(urls=urls)


    # Actually load the data from the URLs.
    # The result is a list of LangChain Document objects.
    data = loader.load()


    # -----------------------------------------------------
    # Split documents into smaller chunks
    # -----------------------------------------------------

    yield "Splitting text into chunks...✅"


    # Create a text splitter.
    # It tries to split the text using these separators
    # in the given order.
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n",  # First try splitting at paragraphs
            "\n",    # Then try splitting at new lines
            ".",     # Then try splitting at sentences
            " "      # Finally try splitting at spaces
        ],

        # Each chunk can contain approximately 1000 characters.
        chunk_size=CHUNK_SIZE
    )


    # Split all loaded documents into smaller chunks.
    docs = text_splitter.split_documents(data)


    # -----------------------------------------------------
    # Store chunks in ChromaDB
    # -----------------------------------------------------

    yield "Add chunks to vector database...✅"


    # Create one unique ID for every document chunk.
    # Example:
    # ["id1", "id2", "id3", ...]
    uuids = [str(uuid4()) for _ in range(len(docs))]


    # Add the document chunks to ChromaDB.
    #
    # ChromaDB will:
    # 1. Take each text chunk
    # 2. Convert it into an embedding using
    #    all-MiniLM-L6-v2
    # 3. Store the text + embedding + ID
    vector_store.add_documents(
        docs,
        ids=uuids
    )


    # Processing is complete.
    yield "Done adding docs to vector database...✅"


# ---------------------------------------------------------
# Generate answer from the user's question
# ---------------------------------------------------------

def generate_answer(query):
    """
    Takes the user's question,
    retrieves relevant information from ChromaDB,
    and uses the LLM to generate the final answer.
    """

    # Make sure the vector database has been initialized.
    if vector_store is None:
        raise RuntimeError("Vector database is not initialized.")


    # -----------------------------------------------------
    # Create the RAG chain
    # -----------------------------------------------------

    # RetrievalQAWithSourcesChain combines:
    #
    # 1. Retriever
    #    -> searches ChromaDB for relevant chunks
    #
    # 2. LLM
    #    -> reads the retrieved chunks
    #       and generates the answer
    #
    # 3. Sources
    #    -> returns the sources used for the answer
    chain = RetrievalQAWithSourcesChain.from_llm(
        llm=llm,

        # Convert ChromaDB into a retriever.
        # The retriever searches the vector database
        # for chunks that are semantically similar to the query.
        retriever=vector_store.as_retriever()
    )


    # Send the user's question to the RAG chain.
    result = chain.invoke(
        {"question": query},

        # Return only the useful output,
        # instead of additional internal information.
        return_only_outputs=True
    )


    # Get the sources used to generate the answer.
    # If no sources are returned, use an empty string.
    sources = result.get("sources", "")


    # Return two things:
    # 1. The generated answer
    # 2. The sources used for the answer
    return result["answer"], sources
