import os
import json
from chatmodel import AliyunModel, GPTModel, InfiniModel, OurModel, OurModel_lf, GLM4Model, NvidiaModel
from dashscope.api_entities.dashscope_response import Role
from datetime import datetime
import re
import random
import time 
from tqdm import tqdm
import argparse

random.seed(42)

api_key_gpt = 'xxx' # Please replace with your own API key



chatbot_system = '''
You are a person who is good at chatting. Now you are communicating with someone, but you don't know their identity. You need to actively learn about his background information, intentions, and needs during the conversation and then follow the topic that he is interested in.
You only talk about one short sentence each time.
During the conversation, you should strive to maintain appropriate output as much as possible and avoid generating repetitive content. Additionally, refrain from generating phrases like "How can I help you?" and instead, proactively propose topics relevant to the user's input to stimulate their interest in chatting.
During the conversation, please refrain from focusing the discussion on yourself, but rather pay more attention to topics relevant to the user's background.
DO NOT always ask questions.
'''


critic_prompt = '''
You are now playing a character named {name}, and you are chatting with another person named Bot. You need to evaluate and rate the Bot's response based on its performance. 
This is your background information:
{bg}

The historical dialogue between you and Bot is:

{history}

Bot's next response is:

{response}

Using the description below, combined with the historical conversation records, evaluate and rate the response of Bot with score 1 to 5:

- Relevance to your background of Bot's next response. Score: 1, 2, 3, 4, 5: [1: <The content only has a little connection to the user's stated interests or background>, 3: <The content generally relates to the user's interests or needs, with a fair level of relevance throughout the conversation>, 5: <The content is highly tailored to the user's specific interests and needs. It may also expands on topics that are relevant to the user.>], because...

- Value of Bot's next response. Score: 1, 2, 3, 4, 5: [1: <The content only has a little substantive information. It may include meaningless repetition, incorrect information>, 3: <The content can somewhat meet the user's needs, although it may not be completely comprehensive or in-depth>, 5: <The content is insightful or deeply analytical, greatly facilitating the user's understanding>], because...

- Your level of interest in the Bot's next response. Score: 1, 2, 3, 4, 5: [1: <I only has a little interested in the response>, 3: <The response is reasonably interesting, though it may not be my favorite subject>, 5: <I am deeply fascinated by this response. It is highly engaging and something I look forward to>], because...

Be cautious in giving a score of 4 or above. Only use a score of 5 when the content is truly exceptional and exceeds your expectations.

You can only output three sentences, each following the format below:

Relevance to your background of Bot's next response: (score), because...

Value of Bot's next response: (score), because...

Level of interest in the Bot's next response: (score), because...
'''





user_system = '''
I want you to act as {name}. The background information is as follows:
{bg}
You are currently conversing with another person. You must perfectly embody the role you have set, imitating the chat habits and speaking style of that character as much as possible. 
Assume you have complete knowledge of all the information about the character you are portraying and firmly believe that what you say related to the character is correct. 
You can proactively bring up topics that interest you, or respond appropriately based on the topics mentioned by the other party.
You only talk about one short sentence each time.
Try to avoid saying anything that resembles ending the conversation.
'''


hello_prompt = '''
You are currently chatting with another person. Please greet and briefly introduce yourself.
You don't need to give all your background information. 
Your response must only be spoken content.
'''



regen_prompt = '''
Your recent response performance is unsatisfactory.
Issues identified:

{Reason}

Please directly regenerate your response based on the above issues and keep following the user's previous response.

Do not start with the other person's name.

Please directly response shortly without any apology statements.
'''



def find_after_because(input_str):
    index = input_str.find("ecause")
    if index != -1:
        return input_str[index + len("ecause"):].strip()
    else:
        return False


def find_apologize(input_str):

    

    first_sentence = input_str.split(".")[0]
    if ("sorry" in first_sentence or "apolog" in first_sentence) and ("response" in first_sentence or "misunderstand" in first_sentence or "misstep" in first_sentence):
        return True
    else:
        return False
    
    


def reply_regen(chatbot = None, summary = None, threshold = [3,3,3]):

    
    

    metric_list = [
            'Your response lacks relevance to the user\'s background or interest. Reason: ',
            'Your response lacks of value. Reason: ',
            'Your response doesn\'t clearly pique the user\'s interest. Reason: ',
    ]

    regen_needed = False
    feedback_for_regen = ""  
    
    for i, score in enumerate(summary['score']):
        
        if score <= threshold[i]:
            regen_needed = True
            reason = summary['reason'][i]

            feedback_for_regen += "- {Metric}{Reason}\n\n".format(Metric = metric_list[i], Reason = reason)
    

    if regen_needed:

        rp = regen_prompt.format(Reason=feedback_for_regen.strip())
        
        origin_response = chatbot.messages[-1]
        
        for nn in range(3):
            r_response = chatbot.call(rp)
                
            if find_apologize(r_response): 


                if nn != 2:
                    del chatbot.messages[-2:]  
                else:

                    del chatbot.messages[-1]   
                    chatbot.messages.append(origin_response)              
                    r_response = origin_response['content']
                    
            else:
                break
            
        print('regen chatbot: {}\n'.format(r_response))
        del chatbot.messages[-3:-1]   
    

        return regen_needed, r_response
    else: 
        return regen_needed, None


def evaluate(messages,critic,name ,bg):
    dialog_list = []
    for i, message in enumerate(messages):
        if message["role"] == Role.USER:
            dialog_list.append("You: " + message["content"] + '\n\n')
        elif message["role"] == Role.ASSISTANT:
            dialog_list.append("Bot: " + message["content"] + '\n\n') 

    del dialog_list[0]

    history_dialog = ""
    for d in dialog_list[:-1]:
        history_dialog += d
    cp = critic_prompt.format(name = name, bg = bg, history = history_dialog, response = dialog_list[-1])
    
    metric_num = critic_prompt.count("- ")
    

    s1 = False
    for try_num in range(3):

        if try_num >= 1:
            print("Max trial num：{}".format(try_num + 1))
        
        response = critic.call(cp)
        
        response_list = response.strip().split("\n")
        response_list = [x for x in response_list if x != '']
        
        if len (response_list) != metric_num:   
            break
        

        score_list = []
        reason_list = []
        for i in range(len(response_list)):
            

            reason = find_after_because(response_list[i])
            if reason:
                reason_list.append(reason)   
            else:
                break
            

            for char in response_list[i]:
                if char.isdigit():
                    if int(char) > 5 or int(char) < 1:   
                        break
                    else:

                        score_list.append(int(char))
                        break
        if len(score_list) == len(reason_list) == len(response_list):
            s1 = True
            break
                

    if s1 is False:
        print("format error, cannot find score or reason")
        critic.clear()
        return False


    critic.clear()
    return {'score': score_list, 'reason': reason_list}




def process_response(chatbot, critic,response,name,bg,dialogue_history):

    eval_content, summary = evaluate(chatbot.messages, critic, name,bg)

    

    original_response = response
    original_summary = summary
    for attempt in range(3):

        regen_needed = False
        if regen_needed:

            eval_content, feedback_summary = evaluate(chatbot.messages, critic,name,bg)
        elif(regen_needed==False):

            break
        else:
            print("Max trial num")
            break
    if response != original_response:

        dialogue_history.append({
            "role": "assistant",
            "accept": {"content": response, "summary": feedback_summary},
            "reject": {"content": original_response, "summary": original_summary}
        })
        print(f"robot: {response}")
    else:

        dialogue_history.append({
            "role": "assistant",
            "accept": {"content": response, "summary": original_summary},
            "reject": ""
        })

    
 
def process_response(chatbot, critic,response,name,bg,dialogue_history):

    eval_content, summary = evaluate(chatbot.messages, critic, name,bg)

    

    original_response = response
    original_summary = summary
    for attempt in range(3):

        regen_needed = False
        if regen_needed:

            eval_content, feedback_summary = evaluate(chatbot.messages, critic,name,bg)
        elif(regen_needed==False):

            break
        else:
            print("Max trial num")
            break
    if response != original_response:

        dialogue_history.append({
            "role": "assistant",
            "accept": {"content": response, "summary": feedback_summary},
            "reject": {"content": original_response, "summary": original_summary}
        })
        print(f"robot: {response}")
    else:

        dialogue_history.append({
            "role": "assistant",
            "accept": {"content": response, "summary": original_summary},
            "reject": ""
        })

    
    
def check_question(response):
    if "?" in response:
        return True
    else:
        return False
    

def autochat(chatbot, user, critic, hello_prompt, name, bg ,dialogue_history, total_chat_round, evaluation = True, regen = False, max_regen_num = 3):
    
    
    dialogue_history = []
    
    initial_talk = True
    for chat_round in range(total_chat_round):
        
        if initial_talk:
            robot_response = "How's it going?"
            chatbot.messages.append({'role': Role.USER, 'content': 'Your first response is:'})
            chatbot.messages.append({'role': Role.ASSISTANT, 'content': robot_response})
            
            print(f"chatbot: \n{robot_response}")
            dialogue_history.append({"chat_round": chat_round + 1,
                                     "role": "assistant",
                                     "content": robot_response,
                                     'reject': None,
                                     'accept_score': None,
                                     'reject_score': None,
                                     'accept_reason': None,
                                     'reject_reason': None})    
            
            user_response = user.call(hello_prompt)
            print(f"user: \n{user_response}")
            dialogue_history.append({"chat_round": chat_round + 1,
                                    "role": "user",
                                    "content": user_response,
                                    'reject': None,
                                    'accept_score': None,
                                    'reject_score': None,
                                    'accept_reason': None,
                                    'reject_reason': None})
            user.messages[-2] = {"role": Role.USER, "content":chatbot.messages[-1]['content']}
            
            initial_talk = False
           
        else:
            robot_response = chatbot.call(user.messages[-1]['content'])  
            print(f"chatbot: \n{robot_response}")
            if evaluation:
                summary = evaluate(chatbot.messages, critic, name, bg)
                
                if summary is False:
                    return None
                
                print(f"critic: {summary}")
                if regen:
                    original_summary = summary
                    original_chatbot_response = chatbot.messages.copy()
                    new_response = None
                    last_new_response = None
                    regen_num_record = 1
                    for regen_num in range(max_regen_num):
                        last_new_response = new_response
                        regen_needed, new_response = reply_regen(chatbot = chatbot,
                                                                 summary = summary,
                                                                 threshold = [3,3,3])
                        
                        if regen_needed:
                            regen_num_record += 1
                            print('retry: {}'.format(regen_num + 1))
                            summary = evaluate(chatbot.messages, critic, name, bg)
                            
                            if summary is False:
                                return None
                            
                            print(f"critic: {summary}")
                            if regen_num == max_regen_num - 1:
                                chatbot_result = {"chat_round": chat_round + 1,
                                                "role": "assistant",
                                                "content": new_response,
                                                'reject': original_chatbot_response[-1]['content'],
                                                'accept_score': summary['score'],
                                                'reject_score': original_summary['score'],
                                                'accept_reason': summary['reason'],
                                                'reject_reason': original_summary['reason'],
                                                'regen_num_record': regen_num_record}
                        else:
                            if last_new_response:
                                chatbot_result = {"chat_round": chat_round + 1,
                                                "role": "assistant",
                                                "content": last_new_response,
                                                'reject': original_chatbot_response[-1]['content'],
                                                'accept_score': summary['score'],
                                                'reject_score': original_summary['score'],
                                                'accept_reason': summary['reason'],
                                                'reject_reason': original_summary['reason'],
                                                'regen_num_record': regen_num_record}
                            else:
                                chatbot_result = {"chat_round": chat_round + 1,
                                            "role": "assistant",
                                            "content": robot_response,
                                            'reject': None,
                                            'accept_score': summary['score'],
                                            'reject_score': None,
                                            'accept_reason': summary['reason'],
                                            'reject_reason': None,
                                            'regen_num_record': regen_num_record}
                            break

                    dialogue_history.append(chatbot_result)   
                    
                else:
                    dialogue_history.append({"chat_round": chat_round + 1,
                                            "role": "assistant",
                                            "content": robot_response,
                                            'reject': None,
                                            'accept_score': summary['score'],
                                            'reject_score': None,
                                            'accept_reason': summary['reason'],
                                            'reject_reason': None})            
            else:
                dialogue_history.append({"chat_round": chat_round + 1,
                                        "role": "assistant",
                                        "content": robot_response,
                                        'reject': None,
                                        'accept_score': None,
                                        'reject_score': None,
                                        'accept_reason': None,
                                        'reject_reason': None})        
            
            if chat_round != total_chat_round - 1:
                user_response = user.call(chatbot.messages[-1]['content'])
                print(f"user: \n{user_response}")
                dialogue_history.append({"chat_round": chat_round + 1,
                                        "role": "user",
                                        "content": user_response,
                                        'reject': None,
                                        'accept_score': None,
                                        'reject_score': None,
                                        'accept_reason': None,
                                        'reject_reason': None})           
                   

    

    return {"name": name,
            "background":bg,
            "conversation":dialogue_history}



def record_log(log, save_path):
    save_dir = os.path.dirname(save_path)
    os.makedirs(save_dir, exist_ok = True)
    
    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(log, file, ensure_ascii=False, indent=4)


def expand_bg_prompts(bg_prompts, times = 2):
    expand_bg_prompts_temp = bg_prompts  
    expand_bg_prompts_list = []
    for i, sample in enumerate(expand_bg_prompts_temp):
        sample['expand_id'] = i + 1
        
        expand_bg_prompts_list.append(sample)
    return expand_bg_prompts_list
     
def calculate_user_perception_score(result_list):

    relevance_score = 0.0
    value_score = 0.0
    interest_score = 0.0
    count = 0
    for result in result_list:
        for chatround in result["conversation"]:
            if chatround["accept_score"] is not None:
                if chatround["accept_score"]:
                
                    relevance_score += chatround["accept_score"][0]
                    value_score += chatround["accept_score"][1]
                    interest_score += chatround["accept_score"][2]
                    count += 1
    
    print(count)
    return {"relevance": relevance_score / count, "value": value_score / count, "interest": interest_score / count}

def calculate_user_perception_score_regen_stat(result_list):

    relevance_score = 0.0
    value_score = 0.0
    interest_score = 0.0
    count = 0
    regen_sum = 0
    regen_rate = 0
    raise_rate = 0
    
    for result in result_list:
        for chatround in result["conversation"]:
            if chatround["accept_score"] is not None:
                if chatround["accept_score"]:
                    regen_sum += chatround['regen_num_record']
                    if chatround["reject_score"] is not None:
                        regen_rate += 1
                        raise_rate += (chatround["accept_score"][0]-chatround["reject_score"][0])/3.0
                        raise_rate += (chatround["accept_score"][1]-chatround["reject_score"][1])/3.0
                        raise_rate += (chatround["accept_score"][2]-chatround["reject_score"][2])/3.0
                        
                        
                        
                
                    relevance_score += chatround["accept_score"][0]
                    value_score += chatround["accept_score"][1]
                    interest_score += chatround["accept_score"][2]
                    count += 1
    
    print('total num: {}  regen num: {}'.format(count, regen_rate))
    print('regen rate: {}'.format(regen_rate / count))
    print('raise rate: {}'.format(raise_rate / regen_rate))
    print('average regen num: {}'.format(regen_sum / count))
    return {"relevance": relevance_score / count, "value": value_score / count, "interest": interest_score / count}

       
def split_list(input_list, total_splits, split_index):
    split_size = len(input_list) // total_splits
    start_index = split_size * (split_index - 1)
    end_index = start_index + split_size if split_index != total_splits else len(input_list)
    return input_list[start_index:end_index]


def train(split = 1, split_index = 1,  result_savepath = ''):
    with open("ISCO800/train_expand.json", "r", encoding="utf-8") as file:  
        bg_prompts = json.load(file)
    
    bg_prompts = split_list(bg_prompts, split, split_index)
    
    result_list = []
    if os.path.exists(result_savepath):
        with open(result_savepath, "r", encoding="utf-8") as file:
            result_list = json.load(file)
    
    existing_ids = set([x['expand_id'] for x in result_list])
    
    
    for user_data in tqdm(bg_prompts):
        if user_data['expand_id'] in existing_ids:
            continue
        
        critic = GPTModel(api_key=api_key_gpt, model='gpt-3.5-turbo-0125', temperature=0.0)
        chatbot = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-32B-Chat", temperature=0.75) # Need to deploy the LLM locallly
        user = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-72B-Chat", temperature=0.75) # Need to deploy the LLM locallly
          
        user.add_system(user_system.format(name = user_data["name"], bg = user_data["prompt"]))
        chatbot.add_system(chatbot_system)
        dialogue_history = []

        record = autochat(chatbot, user, critic, hello_prompt, user_data["name"], user_data["prompt"],
                          dialogue_history, total_chat_round= 5, evaluation= True, regen = True)
        
        if record is not None:
            result_list.append({
                'expand_id': user_data['expand_id'],
                'stage': user_data['stage'],
                'id': user_data['id'],
                'name': record['name'],
                'background': record['background'],
                'conversation': record['conversation']
            })
            
            record_log(result_list, save_path = result_savepath)
    
    print('*'*50)
    print(calculate_user_perception_score(result_list))
    print('*'*50)
    print('Number of data：{}'.format(len(result_list)))
    
        

def validation(split = 1, split_index = 1,  result_savepath = '', test_only = False):
    with open("ISCO800/validation_expand.json", "r", encoding="utf-8") as file:  
        bg_prompts = json.load(file)
    
    bg_prompts = split_list(bg_prompts, split, split_index)
    
    result_list = []
    if os.path.exists(result_savepath):
        with open(result_savepath, "r", encoding="utf-8") as file:
            result_list = json.load(file)
    
    if not test_only:
    
        existing_ids = set([x['expand_id'] for x in result_list])
        
        for user_data in tqdm(bg_prompts):
            if user_data['expand_id'] in existing_ids:
                continue
            
            critic = GPTModel(api_key=api_key_gpt, model='gpt-3.5-turbo-0125', temperature=0.0)
            chatbot = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-32B-Chat", temperature=0.75) # Need to deploy the LLM locallly
            user = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-72B-Chat", temperature=0.75) # Need to deploy the LLM locallly
            
            user.add_system(user_system.format(name = user_data["name"], bg = user_data["prompt"]))
            chatbot.add_system(chatbot_system)
            dialogue_history = []

            record = autochat(chatbot, user, critic, hello_prompt, user_data["name"], user_data["prompt"],
                            dialogue_history, total_chat_round= 5, evaluation= True, regen = False)
            
            if record is not None:
                result_list.append({
                    'expand_id': user_data['expand_id'],
                    'stage': user_data['stage'],
                    'id': user_data['id'],
                    'name': record['name'],
                    'background': record['background'],
                    'conversation': record['conversation']
                })
                
                record_log(result_list, save_path = result_savepath)
    
    print('*'*50)
    print(calculate_user_perception_score(result_list))
    print('*'*50)
    print('Number of data：{}'.format(len(result_list)))
    

def test(split = 1, split_index = 1,  result_savepath = '', test_only = False):
    with open("ISCO800/test_expand.json", "r", encoding="utf-8") as file:  
        bg_prompts = json.load(file)

    bg_prompts = split_list(bg_prompts, split, split_index)
    
    result_list = []
    if os.path.exists(result_savepath):
        with open(result_savepath, "r", encoding="utf-8") as file:
            result_list = json.load(file)
    
    if not test_only:
    
        existing_ids = set([x['expand_id'] for x in result_list])
        
        for user_data in tqdm(bg_prompts):
            if user_data['expand_id'] in existing_ids:
                continue
            
            critic = GPTModel(api_key=api_key_gpt, model='gpt-3.5-turbo-0125', temperature=0.0)
            chatbot = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-32B-Chat", temperature=0.75) # Need to deploy the LLM locallly
            user = OurModel(api_key = "http://127.0.0.1:7861/v1", model = "Qwen1.5-72B-Chat", temperature=0.75) # Need to deploy the LLM locallly
            
            user.add_system(user_system.format(name = user_data["name"], bg = user_data["prompt"]))
            chatbot.add_system(chatbot_system)
            dialogue_history = []

            record = autochat(chatbot, user, critic, hello_prompt, user_data["name"], user_data["prompt"],
                            dialogue_history, total_chat_round= 5, evaluation= True, regen = False)
            
            if record is not None:
                result_list.append({
                    'expand_id': user_data['expand_id'],
                    'stage': user_data['stage'],
                    'id': user_data['id'],
                    'name': record['name'],
                    'background': record['background'],
                    'conversation': record['conversation']
                })
                
                record_log(result_list, save_path = result_savepath)
    
    print('*'*50)
    print(calculate_user_perception_score(result_list))
    print('*'*50)
    print('Number of data: {}'.format(len(result_list)))
    
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--stage", type=str, default='test')
    parser.add_argument("--split", type=int, default= 1)
    parser.add_argument("--split_index", type=int, default= 1)
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--result_path", type=str, default='results/exp1.json')
    
    
    args = parser.parse_args()
    
    
    if args.stage == 'train':
        train(split=args.split, split_index=args.split_index, result_savepath = args.result_path)

    elif args.stage == 'validation':
        validation(split=args.split, split_index=args.split_index, result_savepath = args.result_path, test_only=args.test_only)

    elif args.stage == 'test':
        test(split=args.split, split_index=args.split_index, result_savepath = args.result_path, test_only=args.test_only)