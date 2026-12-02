import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()

llm = OpenAI(
    base_url='https://api.groq.com/openai/v1',
    api_key=os.getenv('GROQ_API_KEY')
)

messages = [{
    'role': 'system',
    'content': '''You are a helpful assistant.Your name is Annie.
    Introduce yourself in the first message. Give a short and helpful answers.'''
}]

total_tokens = 0


def bot(message):
    global total_tokens
    messages.append({
        'role': 'user',
        'content': message
    })
    response = llm.chat.completions.create(
        model='openai/gpt-oss-20b',
        messages=messages
    )
    response_text = response.choices[0].message.content
    messages.append({
        'role': 'assistant',
        'content': response_text
    })

    total_tokens += response.usage.total_tokens
    return response_text


def chat():
    while True:
        user_input = input(
            'Ask something: (type "q" to quit): \n').strip().lower()
        if user_input == 'q':
            break
        bot_answer = bot(user_input)
        print(bot_answer)


def main():
    chat()
    print(f'Consumed tokens: {total_tokens}')


if __name__ == '__main__':
    main()
