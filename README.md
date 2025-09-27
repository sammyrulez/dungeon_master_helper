# D&D Adventure Helper

This tool helps Dungeon Masters process D&D adventure PDFs by:
1. Extracting text and information about encounters
2. Identifying maps associated with each encounter
3. Creating embeddings using OpenAI to enable semantic searching through your adventures

## Setup

### Requirements
- Python 3.12 or higher
- OpenAI API key

### Installation

Install dependencies using UV:
```bash
uv pip install pypdf openai Pillow llama-index llama-index-embeddings-openai pymupdf pymupdf4llm
```

Or install using the project dependencies:
```bash
uv pip install -e .
```

### Environment Variables
Set your OpenAI API key:
```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

Run the main script:
```bash
python main.py
```

The script will:
1. Prompt you for the path to a D&D adventure PDF
2. Process the PDF to extract encounters and maps
3. Generate embeddings for each encounter using OpenAI
4. Save the processed data to JSON files
5. Save extracted maps as PNG files
6. Allow you to query for encounters semantically

### Output Files

All output files are saved in an `output` directory:
- `{adventure_name}_processed.json`: Complete data including embeddings
- `{adventure_name}_readable.json`: Human-readable version without embeddings
- `maps/`: Directory containing extracted map images

## Semantic Searching

After processing an adventure, you can search for encounters using natural language queries. For example:
- "dragon attack in a cave"
- "undead creatures in a forest"
- "trap in a dungeon"

The tool will return the most semantically similar encounters based on your query.

## Note

This tool uses heuristics to identify encounters and match them with maps. Depending on the format and layout of your adventure PDF, results may vary.