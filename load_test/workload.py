SYSTEM_PROMPT = "You are a helpful assistant. Be concise and accurate."

# Varied prompt bank: short factual, medium analytical, longer generative.
# Cycling through these ensures the model isn't answering the same token sequence
# every time, which would skew caching-related metrics.
QUESTIONS = [
    # Short factual — expect ~10-30 output tokens, fast TTFT
    "What is the capital of France?",
    "What year was Python first released?",
    "How many bytes are in a gigabyte?",
    "What is the time complexity of binary search?",
    "Name three properties of a RESTful API.",

    # Medium analytical — expect ~60-150 output tokens
    "Explain the difference between TCP and UDP in two to three sentences.",
    "What are the tradeoffs between REST and GraphQL APIs?",
    "Describe the CAP theorem and its practical implications for distributed systems.",
    "What is the difference between a process and a thread?",
    "How does consistent hashing help with horizontal scaling?",

    # Longer generative — expect ~150-300 output tokens, useful for throughput stress
    "Write a Python function that checks if a string is a palindrome, with tests.",
    "Explain how a hash table handles collisions, covering open addressing and chaining.",
    "List and briefly describe the SOLID principles in software design.",
    "How does Python's garbage collector handle reference cycles?",
    "Describe a B-tree: structure, why databases use them, and how inserts work.",
]
