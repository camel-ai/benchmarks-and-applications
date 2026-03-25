# Data Directory

This directory is for storing the Weibo Rumor Detection (rumdect) dataset.

## Dataset Source

The Weibo dataset is from the **Mean-Field-LLM** project:

**GitHub Repository**: https://github.com/Miracle1207/Mean-Field-LLM
**Data Location**: `mf_llm/data/rumdect/`

## Dataset Structure

Clone the repository and copy the data:

```bash
# Clone the Mean-Field-LLM repository
git clone https://github.com/Miracle1207/Mean-Field-LLM.git

# Copy the data directory to this benchmark
cp -r Mean-Field-LLM/mf_llm/data/rumdect ./data/
```

After setup, you should have:

```
data/
└── rumdect/
    ├── Weibo.txt              # Event metadata (event_id, label, post_ids)
    ├── readme.txt             # Dataset description
    └── Weibo/
        ├── test/              # Test dataset
        │   ├── 3533780360431082.json
        │   ├── 4264473811.json
        │   ├── 5484516113.json
        │   ├── 6143639461.json
        │   ├── 7577781753.json
        │   ├── 7689288299.json
        │   └── ... (event JSON files)
        └── train/             # Training dataset
            └── ... (event JSON files)
```

## Dataset Description

- **Source**: Sina Weibo community management center
- **Total Events**: 4,664 labeled events
- **Labels**: 1 = rumor, 0 = non-rumor
- **Format**: Each event is a JSON file named by event_id
  - Contains all posts (comments) in the propagation thread
  - Source post (first post) serves as the main claim
