from src.popeye.tokenization.bilingual_tokenizer import BilingualTokenizer

tokenizer = BilingualTokenizer()

samples = [
    "I want to lose fat and build muscle.",
    "عايز أخس وأبني عضلات.",
    "عايز أعمل workout أربع أيام في الأسبوع.",
    "ما الفرق بين Protein وCarbohydrates؟",
]

for text in samples:
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print("\nOriginal:", text)
    print("Decoded:", decoded)

    assert decoded == tokenizer.normalize(text)

print("\nBilingual tokenizer tests passed!")
