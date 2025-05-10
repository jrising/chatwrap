def load_log(system_message, filepath):
    if system_message:
        messages = [{"role": "system", "content": system_message}]
    else:
        messages = []
    current_role = None
    current_message = None
    with open(filepath, 'r') as fp:
        for line in fp:
            if line[:2] == '**':
                if current_role is not None:
                    messages.append({'role': current_role, 'content': current_message})
                current_role = line[2:].strip().replace('**:', '')
                current_message = ""
            elif line[:2] == '> ':
                current_message += line[2:]

    messages.append({'role': current_role, 'content': current_message})
    return messages

def save_log(filepath, messages):
    with open(filepath, 'w') as fp:
        before_user = True
        for message in messages:
            if message['role'] == 'system':
                continue
            messagetext = message['content']
            if message['role'] == 'assistant' and before_user:
                messagetext = messagetext[:100]
            else:
                before_user = False

            fp.write(f"**{message['role']}**:\n")
            lines = messagetext.strip().split("\n")
            while len(lines) > 1 and lines[-1] == '':
                lines = lines[:-1]
            for line in lines:
                fp.write(f"> {line}\n")
