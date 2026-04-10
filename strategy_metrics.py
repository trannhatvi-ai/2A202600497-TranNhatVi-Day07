from src.chunking import ChunkingStrategyComparator
from pathlib import Path

text = Path("data/machine_learning.md").read_text(encoding="utf-8")
comparator = ChunkingStrategyComparator()
results = comparator.compare(text, chunk_size=500)

for strategy, metrics in results.items():
    print(f"{strategy}: Count={metrics['count']}, AvgLen={metrics['avg_length']:.2f}")
