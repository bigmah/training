import urllib.request

url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "input.txt")

with open("shakespear.txt", encoding="utf-8") as f:
    text = f.read()

print(len(text))
print(text[:500])
