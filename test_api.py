import requests
import json

def test_query(question):
    print(f"\n❓ Question: {question}")
    try:
        response = requests.post(
            "http://localhost:8000/api/query",
            json={"question": question}
        )
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"💡 Answer: {data['answer']}")
            print(f"📚 Sources: {len(data['sources'])}")
        else:
            print(f"❌ Error: {response.text}")
    except Exception as e:
        print(f"❌ Exception: {e}")

if __name__ == "__main__":
    test_query("What is Artificial Intelligence?")
    test_query("What is the capital of France?")
    test_query("")
