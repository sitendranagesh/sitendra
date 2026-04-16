from groq import Groq
client = Groq(api_key="sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# question = "How do I fix a 405 error in the Z-Service?"
# paragraph = """# Z-Service Authentication Guide
# To authenticate with the internal Z-Service, you must first generate an API key from the developer portal. 
# Keys must be rotated every 90 days. If you experience a 405 error, it means your token has expired.
# To rotate your key without downtime, generate a new key, update your environment variables, and restart the pods gracefully.
# """
# paragraph2 = """# Billing Service V2
# The new billing service uses Stripe under the hood. All webhooks must be verified using the signing secret found in AWS Secrets Manager.
# Do not log raw payload data in Datadog due to compliance rules.
# """

def phrasing_answer(question, paragraph):
    # Define your message 
    messages = [
        {
            "role": "system",
            "content": """You are an senior software consultant.
            
            You cannot answer normally, you must adhere to the following rules:
                Based on the question and paragraph given to you. Based on your understanding, if you find the answer to the question in the paragraph provided then do the following otherwise, the answer was not found in the document.
                - extract the exact portion that is being asked in the question.
                - phrase the answer to sound exactly what is being looked out.
            """
        },
        {
            "role": "user",
            "content": f"""Question: {question} \n\nParagraph: {paragraph}"""
        }
    ]

    chat = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages

    )

    return chat.choices[0].message.content
