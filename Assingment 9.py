import nltk
from pathlib import Path
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.util import ngrams
from nltk import pos_tag, ne_chunk
from collections import Counter

def ensure_nltk_resource(path, package):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(package, quiet=True)


ensure_nltk_resource('tokenizers/punkt', 'punkt')
ensure_nltk_resource('tokenizers/punkt_tab', 'punkt_tab')
ensure_nltk_resource('corpora/wordnet', 'wordnet')
ensure_nltk_resource('taggers/averaged_perceptron_tagger', 'averaged_perceptron_tagger')
ensure_nltk_resource('taggers/averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger_eng')
ensure_nltk_resource('chunkers/maxent_ne_chunker', 'maxent_ne_chunker')
ensure_nltk_resource('chunkers/maxent_ne_chunker_tab', 'maxent_ne_chunker_tab')
ensure_nltk_resource('corpora/words', 'words')
ensure_nltk_resource('corpora/stopwords', 'stopwords')

# Load raw text data from files in the same directory as this script
base_dir = Path(__file__).resolve().parent
text_files = {
    "RJ_Lovecraft": "RJ_Lovecraft.txt",
    "RJ_Tolkein": "RJ_Tolkein.txt",
    "RJ_Martin": "RJ_Martin.txt",
    "Martin": "Martin.txt",
}

texts = {}
for name, file_name in text_files.items():
    file_path = base_dir / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Missing input file: {file_path}")
    try:
        texts[name] = file_path.read_text(encoding='utf-8')
    except UnicodeDecodeError:
        texts[name] = file_path.read_text(encoding='latin-1')

lemmatizer = WordNetLemmatizer()
stemmer = PorterStemmer()
stop_words = set(nltk.corpus.stopwords.words('english'))

def process_text(text):
    # Tokenization and cleanup
    tokens = [word.lower() for word in word_tokenize(text) if word.isalpha()]
    # Lemmatization
    lemmas = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    # Stemming
    stems = [stemmer.stem(t) for t in tokens if t not in stop_words]
    # Named Entities
    ne = ne_chunk(pos_tag(tokens))
    entities = [chunk for chunk in ne if hasattr(chunk, 'label')]
    # Trigrams
    trigrams = list(ngrams([word.lower() for word in word_tokenize(text) if word.isalnum()], 3))
    
    return Counter(lemmas).most_common(20), Counter(stems).most_common(20), len(entities), Counter(trigrams).most_common(10)

# Execution
results = {}
for name, content in texts.items():
    results[name] = process_text(content)
    print(f"--- Analysis for {name} ---")
    print(f"Top 20 Lemmas: {results[name][0]}")
    print(f"Top 20 Stems: {results[name][1]}")
    print(f"Named Entity Count: {results[name][2]}")
    print(f"Top 10 Trigrams: {results[name][3]}\n")