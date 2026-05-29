from copy import deepcopy
import string
import re

def remove_duplicates(input_list):
    seen = set()
    result = []
    for item in input_list:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result

def get_pred(pred_text):

    pred_text = pred_text.strip()
    pred_text = pred_text.replace("<think>\n\n</think>\n\n", "")
    prediction = pred_text.split("<SEP>")
    prediction = [p.strip() for p in prediction]
    prediction = [p for p in prediction if len(p) > 0]

    return prediction

def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s

def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1

def eval_precision(prediction, answer, double_check=False):
    prediction = deepcopy(prediction)
    prediction = sorted(prediction, key=len, reverse=True)
    num_pred = len(prediction)
    if len(answer) == 0:
        return 1
    if num_pred == 0:
        return 0
    matched = 0.
    for a in answer:
        for pred in prediction:
            if match(pred, a):
                matched += 1
                prediction.remove(pred)
                break
            if double_check and match(a, pred):
                matched += 1
                prediction.remove(pred)
                break

    return matched / num_pred

def eval_recall(prediction, answer, double_check=False):
    prediction = deepcopy(prediction)
    prediction = sorted(prediction, key=len, reverse=True)
    matched = 0.
    if len(answer) == 0:
        return 1
    for a in answer:
        for pred in prediction:
            if match(pred, a):
                matched += 1
                prediction.remove(pred)
                break
            if double_check and match(a, pred):
                matched += 1
                prediction.remove(pred)
                break
    return matched / len(answer)

def eval_f1(precision, recall):
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)

def eval_hitat1(prediction, answer, double_check=False):
    if len(answer) == 0:
        return 1
    if len(prediction) == 0:
        return 0
    for a in answer:
        if match(prediction[0], a):
            return 1
        if double_check and match(a, prediction[0]):
            return 1
    return 0

def eval_hit(prediction, answer, double_check=False):
    if len(answer) == 0:
        return 1
    for a in answer:
        for pred in prediction:
            if match(pred, a):
                return 1
            if double_check and match(a, pred):
                return 1
    return 0

def eval_all_metrics(prediction, answer, question):
    answer = sorted(remove_duplicates(answer), key=len, reverse=True)

    if 'when' in question.lower() or 'what year' in question.lower():
        for idx in range(len(answer)):
            if '-' in answer[idx] and answer[idx].split('-')[0].isdigit():
                answer[idx] = answer[idx].split('-')[0]

    double_check = any([keyword in question.lower() for keyword in ['when', 'what year', 'which year', 'where', 'sport', "what countr", "language", 'nba finals', 'world series']])
    precision_score = eval_precision(prediction, answer, double_check=double_check)
    recall_score = eval_recall(prediction, answer, double_check=double_check)
    f1_score = eval_f1(precision_score, recall_score)
    hitat1 = eval_hitat1(prediction, answer, double_check=double_check)
    hit = eval_hit(prediction, answer, double_check=double_check)

    return {
        "precision": precision_score,
        "recall": recall_score,
        "f1": f1_score,
        "hit@1": hitat1,
        "hit": hit
    }