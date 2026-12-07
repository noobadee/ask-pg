"""Token counting behind a small injectable interface.
 
The chunker only needs ``count(text) -> int``. Tests and quick iteration use
``WhitespaceTokenCounter``; production runs use ``QwenTokenCounter`` so chunk
sizes match what Qwen3-Embedding-0.6B will actually see.
"""