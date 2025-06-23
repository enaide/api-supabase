from supabase import create_client, Client
from dotenv import load_dotenv
import os

load_dotenv()

url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(url, key)

def get_chunks():
    response = supabase.table("documents_n8n").select('*').execute()
    return response.data


if __name__ == "__main__":
    chunks = get_chunks()
    for chunk in chunks:
        print(chunk)
