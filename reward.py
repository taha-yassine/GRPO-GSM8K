import re

from dataset import REASONING_START, REASONING_END, ANSWER_START, ANSWER_END

match_format = re.compile(
    rf"^[\s]{{0,}}"\
    rf"{REASONING_START}.+?{REASONING_END}.*?"\
    rf"{ANSWER_START}(.+?){ANSWER_END}"\
    rf"[\s]{{0,}}$",
    flags = re.MULTILINE | re.DOTALL
)

def exact_format_reward(responses):
    """Gives +3.0 if the completion strictly matches the REASONING/ANSWER delimited format."""
    rewards = []
    for response in responses:
        reward = 0
        if match_format.search(response) is not None: reward += 3.0
        rewards.append(reward)
    return rewards

def approx_format_reward(responses):
    """Scores approximate format compliance by counting single occurrences of each delimiter."""
    rewards = []
    for response in responses:
        reward = 0
        # Keywords count
        reward += 0.5 if response.count(REASONING_START) == 1 else -1.0
        reward += 0.5 if response.count(REASONING_END)   == 1 else -1.0
        reward += 0.5 if response.count(ANSWER_START)  == 1 else -1.0
        reward += 0.5 if response.count(ANSWER_END)    == 1 else -1.0
        rewards.append(reward)
    return rewards

def accuracy_strict_reward(responses, answer):
    """Compares extracted answers to ground truth using exact/trim matches or near numeric ratios, penalizing mismatches."""

    extracted_responses = [
        guess.group(1)
        if (guess := match_format.search(r)) is not None else None \
        for r in responses
    ]

    rewards = []
    for guess, true_answer in zip(extracted_responses, answer):
        reward = 0
        if guess is None:
            rewards.append(0)
            continue
        # Perfect match
        if guess == true_answer:
            reward += 3.0
        # Match but spaces
        elif guess.strip() == true_answer.strip():
            reward += 1.5
        else:
            # Score based on ratio to true answer
            try:
                ratio = float(guess) / float(true_answer)
                if   ratio >= 0.9 and ratio <= 1.1: reward += 1.0
                elif ratio >= 0.8 and ratio <= 1.2: reward += 0.5
                else: reward -= 1.5 # Penalize wrong answers
            except:
                reward -= 1.5 # Penalize
        rewards.append(reward)
    return rewards

match_numbers = re.compile(
    ANSWER_START + r".*?([\d\.\,]{1,})",
    flags = re.MULTILINE | re.DOTALL
)

def accuracy_flexible_reward(responses, answer):
    """Extracts the first number after ANSWER_START and rewards exact numeric equality, else a small penalty."""

    extracted_responses = [
        guess.group(1)
        if (guess := match_numbers.search(r)) is not None else None \
        for r in responses
    ]

    rewards = []
    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            rewards.append(0)
            continue
        # Convert to numbers
        try:
            true_answer = float(true_answer.strip())
            # Remove commas like in 123,456
            guess = float(guess.strip().replace(",", ""))
            rewards.append(1.5 if guess == true_answer else -0.5)
        except:
            rewards.append(0)
            continue
    return rewards