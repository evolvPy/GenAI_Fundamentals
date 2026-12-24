"""Module 1 - What is AI, and where does Gen AI fit?  All programs, in scene order.
v3 (Dec 21, 2026). Tested with Python 3.13 and scikit-learn 1.9 (the "tested with" line shown on screen).
Run top to bottom (later programs reuse earlier ones).
Program numbers match the narration. "Spot the Bug" is unnumbered, as in the video, and its broken
lines are commented out."""

# ---------- Program 1: reflex ----------
# A simple reflex agent for a two-square vacuum world
def vacuum_agent(location, status):
    if status == "Dirty":
        return "Suck"
    elif location == "A":
        return "Right"
    else:
        return "Left"

print(vacuum_agent("A", "Dirty"))
print(vacuum_agent("A", "Clean"))
print(vacuum_agent("B", "Clean"))

# ---------- Program 2: loop ----------
# The agent loop: sense -> decide -> act
world = {"A": "Dirty", "B": "Dirty"}
location = "A"

for step in range(4):
    status = world[location]                  # sense
    action = vacuum_agent(location, status)   # decide
    print(step, location, status, "->", action)
    if action == "Suck":                      # act
        world[location] = "Clean"
    else:
        location = "B" if action == "Right" else "A"

# ---------- Program 3: model ----------
# A model-based agent remembers what it has seen
def model_based_agent(location, status, memory):
    memory[location] = "Clean" if status == "Dirty" else status
    if status == "Dirty":
        return "Suck"
    if memory.get("A") == "Clean" and memory.get("B") == "Clean":
        return "Stop"
    return "Right" if location == "A" else "Left"
memory = {}
print(model_based_agent("A", "Dirty", memory), memory)
print(model_based_agent("A", "Clean", memory), memory)
print(model_based_agent("B", "Clean", memory), memory)

# ---------- Program 4: utility ----------
# A utility-based agent scores each option and picks the best
options = {"cram tonight": {"score": 8, "sleep_lost": 7, "hours": 5},
           "30 min daily": {"score": 7, "sleep_lost": 1, "hours": 3}}
weights = {"score": 1.0, "sleep_lost": -0.6, "hours": -0.3}

def utility(option):
    return sum(weights[k] * v for k, v in option.items())

for name, option in options.items():
    print(name, round(utility(option), 1))
print("Choose:", max(options, key=lambda n: utility(options[n])))

# ---------- Program 5: rules ----------
# Rule-based AI: a human writes the rules
spam_words = ["free", "winner", "prize", "urgent"]

def is_spam_rules(email):
    text = email.lower()
    return any(word in text for word in spam_words)

print(is_spam_rules("You are a WINNER! Claim your prize"))
print(is_spam_rules("Lecture notes for Monday"))
print(is_spam_rules("Fr33 gift card, act now"))

# ---------- Program 6: learn ----------
# Machine learning: the computer learns the rules from examples
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = ["win a free prize now", "claim your free gift card", "act now to win cash",
          "lecture notes for monday", "study group meets at 5", "lab report due friday"]
labels = ["spam", "spam", "spam", "ham", "ham", "ham"]

vec = CountVectorizer()
model = MultinomialNB().fit(vec.fit_transform(emails), labels)
print(model.predict(vec.transform(["Fr33 gift card, act now",
                                   "notes for the study group"])))

# ---------- Program 7: accuracy ----------
# Performance P: accuracy = correct / total
def accuracy(predictions, answers):
    correct = sum(p == a for p, a in zip(predictions, answers))
    return correct / len(answers)

answers     = ["spam", "ham", "ham", "spam", "ham"]
predictions = ["spam", "ham", "spam", "spam", "ham"]
print("Accuracy:", accuracy(predictions, answers))

train_acc, test_acc = 0.98, 0.80
print("Generalization gap:", round(train_acc - test_acc, 2))

# ---------- Program 8: neuron ----------
# One artificial neuron: weighted sum + bias, then ReLU
def relu(z):
    return max(0.0, z)

def neuron(x, w, b):
    return relu(sum(xi * wi for xi, wi in zip(x, w)) + b)

print(neuron([2, 3], [0.5, -1], 1))
print(neuron([2, 3], [0.5, 1], 1))

# ---------- Program 9: chain ----------
# Deep learning idea: a chain of layers f3(f2(f1(x)))
def f1(x): return 2 * x      # layer 1
def f2(x): return x + 3      # layer 2
def f3(x): return x ** 2     # layer 3

x = 1
print(f1(x), f2(f1(x)), f3(f2(f1(x))))

# ---------- Program 10: bayes ----------
# Bayes' rule: P(spam | "free") from simple rates
p_spam = 0.4                 # 40% of emails are spam
p_free_given_spam = 0.5      # half of spam emails contain "free"
p_free_given_ham = 0.05      # 5% of normal emails contain "free"

p_free = p_free_given_spam * p_spam + p_free_given_ham * (1 - p_spam)
p_spam_given_free = p_free_given_spam * p_spam / p_free
print("P(free) =", round(p_free, 3))
print("P(spam | free) =", round(p_spam_given_free, 3))

# ---------- Spot the Bug (unnumbered) ----------
# # Spot the Bug: classify two new emails
# new_emails = ["free prize inside", "see you at study group"]
# X_new = vec.fit_transform(new_emails)
# print(model.predict(X_new))
# Fix: use vec.transform(new_emails), not vec.fit_transform(new_emails)
print(model.predict(vec.transform(["free prize inside", "see you at study group"])))

# ---------- Program 11: bigram ----------
# A tiny generative model: learn which word follows which
from collections import defaultdict

text = "i like ai . i like python . python likes data . ai likes data"
words = text.split()
follows = defaultdict(list)
for a, b in zip(words, words[1:]):
    follows[a].append(b)
print(dict(follows))

# ---------- Program 12: generate ----------
# Generate new text: pick a next word, append, repeat
import random
random.seed(3)

word, sentence = "i", ["i"]
for _ in range(5):
    word = random.choice(follows[word])
    sentence.append(word)
print(" ".join(sentence))

# ---------- Program 13: sampling ----------
# Next-word sampling: likely is not the same as true
import random
from collections import Counter
random.seed(0)

options = ["mat", "sofa", "moon"]
probs = [0.6, 0.3, 0.1]
picks = random.choices(options, weights=probs, k=1000)
print(Counter(picks))

# ---------- Program 14: loss ----------
# Training signal: loss = -log(probability of the right answer)
import math

for p in [0.8, 0.27, 0.01]:
    print(p, "->", round(-math.log(p), 2))

# ---------- Program 15: gradient descent ----------
# Gradient descent: walk downhill on loss(w) = (w - 3) ** 2
def gradient(w):
    return 2 * (w - 3)              # slope of the loss at w

for lr in [0.01, 0.1, 1.1]:         # three learning rates
    w = 0.0                         # start far from the best value, 3
    for step in range(20):
        w = w - lr * gradient(w)    # step against the slope
    print(f"lr={lr}: w={w:.2f}, loss={(w - 3) ** 2:.2f}")

# ---------- Program 16: scaling ----------
# Scaling law: loss falls predictably as models grow (Kaplan et al.)
alpha = 0.076
for growth in [1, 10, 100]:
    relative_loss = growth ** (-alpha)
    print(f"{growth:>3}x parameters -> loss x {relative_loss:.2f}")

# ---------- Program 17: agent ----------
# A tiny LLM-style agent: a (mock) model decides, a tool acts, repeat
def mock_llm(question, observations):
    if not observations:
        return ("CALL", "multiply", (18, 24))
    return ("ANSWER", f"18 x 24 = {observations[-1]}")

tools = {"multiply": lambda a, b: a * b}
observations = []
while True:
    kind, *rest = mock_llm("What is 18 x 24?", observations)
    if kind == "ANSWER": print(rest[0]); break
    print("Tool call:", rest[0], rest[1]); observations.append(tools[rest[0]](*rest[1]))
