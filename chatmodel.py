import time 
import requests
import json
from openai import OpenAI
from dashscope.api_entities.dashscope_response import Role
import base64
from io import BytesIO
from PIL import Image
import os

global_call_num = 0


class OurModel():
    def __init__(self, api_key, model, temperature=None, max_tokens=None, top_p=None, seed=None) -> None:
        self.api = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.seed = seed
        self.messages = []
        self.initial_flag = True  # Allows for setting initial input for the bot to speak first
        self.present_list = []  # To store dialogue history with potential for critique
        
        
    def call(self, content, add_messages = True) -> str:

        request_body = {
            "query": content,
            "conversation_id": "",
            "history_len": -1,
            "history": self.messages,
            "stream": False,
            "model_name": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "prompt_name": "default"
        }

        for try_num in range(50):
            if try_num >= 1:
                print('尝试第{}次调用大模型'.format(try_num + 1))

            response = requests.post(self.api, json=request_body)

            try:
                res = response.content.decode('utf-8')
                res_json_str = res.split("data: ", 1)[1]

                res_json = json.loads(res_json_str)

                text = res_json.get("text", "")
                if add_messages:
                    self.messages.append({'role': Role.USER, 'content': content})
                    self.messages.append({'role': Role.ASSISTANT,
                                    'content': text})
                return text
            except:
                time.sleep(try_num+1)
        return False
             
            
        
    def add_system(self, system):
        self.messages = [{'role': Role.SYSTEM, 'content': system}]
    
    
    def add_content(self, content):
        self.messages.append({'role': Role.ASSISTANT, 'content': content})

    def save_prompt(self, dialog,content,response):
        self.present_list.append({"history_talk":dialog, "prompt":content, "response":response})
    
    def clear(self):
        self.messages = []
        self.initial_flag = True

class GPTModel():
    def __init__(self, model = 'gpt-3.5-turbo-0125', apikey = None) -> None:

        self.api_key = apikey
        self.model = model
        self.base_url = 'https://api.openai.com/v1'
        self.messages = []  
 
    def call(self, content, image_PIL=None, temperature=0.2, max_tokens = 32, add_messages = False):

        apikey = None
        if isinstance(self.api_key, str):
            apikey = self.api_key
        elif isinstance(self.api_key, list):
            apikey = self.api_key[global_call_num % len(self.api_key)]
            
        else:
            raise ValueError

        client = OpenAI(
            api_key = apikey,
            base_url = self.base_url
        )
        messages = [
        {
            "role": "user",
            "content": content
        }
        ]            

        post_success = False
        for try_num in range(5):
        
            if try_num >= 1:
                print('retry {}/5'.format(try_num + 1))
            try: 
                response = client.chat.completions.create(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens, seed = 1234, stream=False)
                post_success = True
                break
                
            except:
                time.sleep(2*(try_num+1))  
            
        if post_success:
            return response.choices[0].message.content
        else:
            raise ValueError
                 
    def add_system(self, system):
        self.messages = [{'role': 'system', 'content': system}]
    
    def add_content(self, content):
        self.messages.append({'role': 'assistant', 'content': content})
    
    def clear(self):
        self.messages = []




