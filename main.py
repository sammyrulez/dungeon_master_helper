import os
import json
import fitz  # PyMuPDF
import re
import base64
import shutil
import tempfile
import subprocess
from io import BytesIO
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any
import openai
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.multi_modal_llms.openai import OpenAIMultiModal
import pymupdf4llm

class DnDAdventureProcessor:
    """
    Class for processing D&D adventure PDFs, extracting encounter information,
    creating embeddings, and saving related map images.
    """
    
    def __init__(self, openai_api_key: str):
        """
        Initialize the processor with OpenAI API key.
        
        Args:
            openai_api_key (str): OpenAI API key
        """
        self.openai_api_key = openai_api_key
        self.embed_model = OpenAIEmbedding(api_key=openai_api_key)
        
        # Initialize multi-modal model for image classification
        self.multi_modal_model = OpenAIMultiModal(
            model="gpt-4o",
            api_key=openai_api_key
        )
        
        self.text_splitter = SentenceSplitter(
            chunk_size=1000, 
            chunk_overlap=100
        )
        self.encounters = []
        self.output_dir = "output"
        
        # Create output directory if it doesn't exist
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            os.makedirs(os.path.join(self.output_dir, "maps"))
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """
        Extract text from a PDF file using PyMuPDF4LLM.
        
        Args:
            pdf_path (str): Path to the PDF file
            
        Returns:
            str: Extracted text
        """
        # Use PyMuPDF4LLM to convert PDF to markdown
        # This preserves formatting better than plain text extraction
        markdown_text = pymupdf4llm.to_markdown(
            doc=pdf_path,
            write_images=False,  # We'll handle images separately
            page_chunks=False,   # Return a single string
            show_progress=True
        )
        
        return markdown_text
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract images from a PDF file using PyMuPDF4LLM.
        
        Args:
            pdf_path (str): Path to the PDF file
            
        Returns:
            List[Dict[str, Any]]: List of image dictionaries with page_num, image, and score keys
        """
        extracted_images = []
        
        # Create temp directory if it doesn't exist
        temp_dir = os.path.join(self.output_dir, "temp")
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)
        
        try:
            print("Using PyMuPDF4LLM to extract images...")
            
            # Create a temporary directory for images
            temp_out_dir = tempfile.mkdtemp(dir=temp_dir)
            
            # Extract images using PyMuPDF4LLM
            # PyMuPDF4LLM will save images to the specified directory
            markdown_text = pymupdf4llm.to_markdown(
                doc=pdf_path,
                write_images=True,       # Save images as files
                embed_images=False,      # Don't embed in markdown
                image_path=temp_out_dir, # Save to this folder
                image_format="png",      # Use PNG format
                dpi=300,                 # High resolution
                show_progress=True,      # Show progress
                page_chunks=True,        # Need page chunks to get page context
                force_text=False         # Extract as images not text
            )
            
            # Store the page content for later matching
            page_contents = []
            if isinstance(markdown_text, list):
                for page in markdown_text:
                    if isinstance(page, dict):
                        try:
                            page_content = page.get("page_content", "")
                            page_contents.append(page_content)
                        except (AttributeError, TypeError):
                            page_contents.append("")
                    else:
                        page_contents.append("")
            
            # Now process the saved images
            image_files = [f for f in os.listdir(temp_out_dir) if f.endswith('.png')]
            print(f"  Found {len(image_files)} images from PDF")
            
            for filename in image_files:
                try:
                    # Get page number from filename
                    # PyMuPDF4LLM image names might be in different formats
                    page_num = 0
                    try:
                        if filename.startswith("img-"):
                            parts = filename.split('-')
                            if len(parts) >= 3 and parts[1].isdigit():
                                page_num = int(parts[1])  # 0-based
                        elif filename.startswith(os.path.basename(pdf_path)):
                            parts = filename.split('-')
                            if len(parts) >= 2 and parts[1].isdigit():
                                page_num = int(parts[1]) - 1
                    except (IndexError, ValueError):
                        # Default to page 0 if can't determine
                        page_num = 0
                    
                    # Keep page number within bounds
                    page_num = max(0, min(page_num, len(page_contents) - 1))
                    
                    filepath = os.path.join(temp_out_dir, filename)
                    img = Image.open(filepath)
                    width, height = img.size
                    
                    # Skip very small images that are likely icons or decorations
                    if width < 100 or height < 100:
                        continue
                        
                    print(f"  Processing image from page {page_num+1}: {width}x{height}")
                    
                    # Get surrounding text context (if available)
                    context_text = ""
                    if 0 <= page_num < len(page_contents):
                        context_text = page_contents[page_num]
                    
                    # Calculate a "map score" based on size (maps are typically larger)
                    size_score = width * height
                    
                    extracted_images.append({
                        "page_num": page_num,
                        "image_path": filepath,
                        "image": img,
                        "score": size_score,
                        "type": "pymupdf4llm",
                        "context_text": context_text
                    })
                except Exception as e:
                    print(f"  Error processing image {filename}: {e}")
        except Exception as e:
            print(f"Error extracting images: {e}")
        
        # Use the multi-modal model to classify images as RPG maps
        print(f"Found {len(extracted_images)} total images. Classifying them as RPG maps...")
        rpg_maps = self.classify_rpg_maps(extracted_images)
        
        print(f"Identified {len(rpg_maps)} images as RPG maps")
        return rpg_maps
    
    def identify_encounters(self, text: str) -> List[Dict[str, Any]]:
        """
        Identify encounter sections in the text.
        This uses some heuristics to find encounter sections in D&D adventures.
        
        Args:
            text (str): Text to search for encounters
            
        Returns:
            List[Dict[str, Any]]: List of encounter dictionaries
        """
        # Split text into chunks for processing
        chunks = self.text_splitter.split_text(text)
        encounters = []
        
        # Pattern to identify encounter headers (could be adjusted for specific adventures)
        encounter_patterns = [
            r"Encounter \d+[:\.]\s*(.*)",
            r"Combat Encounter[:\.]\s*(.*)",
            r"Random Encounter[s]?[:\.]\s*(.*)",
            r"(.*?) \(Combat Encounter\)",
            r"Encounter with (.*?)[:\.]",
            r"(.*?) Encounter",
            r"(?:Encounter|Battle): (.*?)(?:$|\.)",
        ]
        
        # Phrases that often indicate the start of an encounter section
        encounter_indicators = [
            r"The characters encounter",
            r"The party encounters",
            r"The characters come across",
            r"The adventurers encounter",
            r"The adventurers face",
            r"The party is attacked by",
            r"The characters are attacked by",
            r"Roll initiative",
        ]
        
        # Combine all patterns into a single regex for encounter identification
        all_patterns = encounter_patterns + [f"({indicator})(.*)" for indicator in encounter_indicators]
        
        for i, chunk in enumerate(chunks):
            # Look for any encounter patterns in this chunk
            for pattern in all_patterns:
                matches = re.finditer(pattern, chunk, re.IGNORECASE | re.MULTILINE)
                
                for match in matches:
                    # Extract encounter name based on the matched pattern
                    if len(match.groups()) >= 1:
                        encounter_name = match.group(1)
                    else:
                        encounter_name = f"Unnamed Encounter {len(encounters) + 1}"
                    
                    # Extract the encounter description (text following the header)
                    match_end = match.end()
                    description = chunk[match_end:].strip()
                    
                    # If the description is too short, include the next chunk
                    if len(description) < 200 and i + 1 < len(chunks):
                        description += " " + chunks[i + 1]
                    
                    # Skip entries that are too short or likely false positives
                    if len(description) < 50 or len(encounter_name) < 3:
                        continue
                        
                    # Skip entries where the name is too generic and likely not an encounter
                    lower_name = encounter_name.lower()
                    skip_phrases = ["the characters", "the party", "as the", "if the", "when the"]
                    if any(lower_name.startswith(phrase) for phrase in skip_phrases) and len(lower_name) < 30:
                        # Still include it if it contains specific monster names
                        monster_indicators = ["dragon", "goblin", "orc", "troll", "undead", "zombie", 
                                            "skeleton", "bandit", "cultist", "demon", "devil", "giant"]
                        if not any(monster in description.lower() for monster in monster_indicators):
                            continue
                    
                    # Clean the encounter name
                    encounter_name = encounter_name.strip()
                    if encounter_name.endswith('.'):
                        encounter_name = encounter_name[:-1]
                        
                    # Check for duplicates before adding
                    if not any(e["name"] == encounter_name for e in encounters):
                        encounters.append({
                            "name": encounter_name,
                            "description": description,
                            "chunk_index": i,
                            "full_chunk": chunk,
                        })
        
        # No fallback approach
        
        print(f"Identified {len(encounters)} potential encounters")
        return encounters
    
    def match_maps_to_encounters(self, encounters: List[Dict[str, Any]], 
                                maps: List[Dict[str, Any]], 
                                markdown_text: str) -> List[Dict[str, Any]]:
        """
        Match RPG maps to encounters using semantic analysis of context.
        
        Args:
            encounters (List[Dict[str, Any]]): List of identified encounters
            maps (List[Dict[str, Any]]): List of classified RPG maps
            markdown_text (str): Markdown text of the PDF
            
        Returns:
            List[Dict[str, Any]]: Encounters with matched map information
        """
        if not maps:
            print("No RPG maps found to match to encounters")
            return encounters
            
        # First, estimate the page number for each encounter
        pages = markdown_text.split("\f")  # Form feed character typically separates pages
        
        for encounter in encounters:
            # Try to find which page this encounter is on
            encounter_text = encounter["full_chunk"]
            for i, page in enumerate(pages):
                if encounter_text in page:
                    encounter["estimated_page"] = i
                    break
            
            # If we couldn't find it, make a guess based on position in text
            if "estimated_page" not in encounter:
                encounter["estimated_page"] = int(encounter["chunk_index"] / len(encounters) * len(pages))
        
        # For each map, try to find the most relevant encounter
        for map_data in maps:
            best_match = None
            best_score = 0
            map_context = map_data.get("context_text", "")
            map_description = map_data.get("map_description", "")
            
            for encounter in encounters:
                encounter_text = encounter["description"]
                encounter_name = encounter["name"]
                page_proximity = 1.0 / (1 + abs(map_data["page_num"] - encounter.get("estimated_page", 0)))
                
                # Calculate match score based on:
                # 1. Content similarity (if map name/description appears in encounter text)
                # 2. Page proximity
                # 3. Context similarity
                content_score = 0
                
                # Check if encounter name appears in map description
                if map_description and encounter_name.lower() in map_description.lower():
                    content_score += 5
                
                # Check if map description appears in encounter text
                if map_description and map_description.lower() in encounter_text.lower():
                    content_score += 5
                    
                # Check for common keywords between map context and encounter
                map_keywords = set(re.findall(r'\b\w{3,}\b', map_context.lower()))
                encounter_keywords = set(re.findall(r'\b\w{3,}\b', encounter_text.lower()))
                common_keywords = map_keywords.intersection(encounter_keywords)
                
                # Calculate keyword overlap score
                keyword_score = len(common_keywords) * 2
                
                # Proximity is worth less if we have good content matches
                total_score = content_score + keyword_score + (page_proximity * 10)
                
                if total_score > best_score:
                    best_score = total_score
                    best_match = encounter
            
            # If we found a good match, associate the map with the encounter
            if best_match and best_score > 5:  # Threshold for a decent match
                # Use the existing map filename that was saved during classification
                map_filename = map_data.get("map_filename")
                
                print(f"Matched map {map_filename} to encounter '{best_match['name']}' from page {map_data['page_num']+1}")
                
                # Add map info to the encounter
                best_match["map_filename"] = map_filename
                best_match["map_page"] = map_data["page_num"]
                best_match["map_type"] = map_data.get("map_type", "unknown")
                best_match["map_description"] = map_data.get("map_description", "")
            else:
                print(f"No suitable encounter found for map on page {map_data['page_num']+1}")
        
        # Clean up encounter objects
        for encounter in encounters:
            encounter.pop("chunk_index", None)
            encounter.pop("full_chunk", None)
            encounter.pop("estimated_page", None)
        
        return encounters
    
    def classify_rpg_maps(self, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Use the multi-modal model to classify images as RPG maps.
        
        Args:
            images (List[Dict[str, Any]]): List of extracted images
            
        Returns:
            List[Dict[str, Any]]: List of images classified as RPG maps
        """
        rpg_maps = []
        
        for img_data in images:
            try:
                # Load the image
                image = img_data["image"]
                context_text = img_data.get("context_text", "")
                
                # Short snippet of context for the image
                context_snippet = context_text[:500] + "..." if len(context_text) > 500 else context_text
                
                print(f"  Classifying image from page {img_data['page_num']+1}...")
                
                # Create a prompt for the multi-modal model
                prompt = """
                You are a D&D adventure analyzer specialized in identifying maps for tabletop RPGs.
                Analyze this image and determine if it's a map for a D&D or RPG adventure.
                A map typically shows a layout of rooms, terrain, locations, or battlefields.
                
                Provide your analysis in JSON format with the following fields:
                - is_map: true/false (whether this is a RPG map)
                - confidence: 0-100 (your confidence level)
                - map_type: (e.g. 'dungeon', 'wilderness', 'building', 'city', 'other', 'not_a_map')
                - map_description: (brief description of what the map shows, if it is a map)
                """
                
                # If we have context text, include it
                if context_text:
                    prompt += f"\n\nHere's some surrounding text that might be related to this image:\n{context_snippet}"
                
                # Query the multi-modal model
                from pathlib import Path
                
                # Use the correct approach for OpenAIMultiModal
                from llama_index.core.schema import ImageNode
                from llama_index.core.base.llms.types import ImageBlock
                
                # Create an ImageNode from the image path
                image_path = img_data["image_path"]
                image_node = ImageNode(
                    image_path=image_path,
                    metadata={"page_num": img_data["page_num"]}
                )
                
                # Query the model with the image node
                response = self.multi_modal_model.complete(
                    prompt=prompt,
                    image_documents=[image_node]
                )
                
                # Extract the JSON response
                try:
                    response_text = response.text
                    
                    # Try to extract JSON from the response
                    import json
                    # Find JSON content between code blocks or in the entire response
                    json_match = re.search(r'```(?:json)?\s*(.*?)```', response_text, re.DOTALL)
                    if json_match:
                        json_str = json_match.group(1)
                    else:
                        # Try to find JSON-like content
                        json_str = response_text
                        
                    # Clean up the string to make it valid JSON
                    json_str = json_str.strip()
                    if not (json_str.startswith('{') and json_str.endswith('}')):
                        # Try to find JSON object
                        json_match = re.search(r'(\{.*\})', json_str, re.DOTALL)
                        if json_match:
                            json_str = json_match.group(1)
                    
                    analysis = json.loads(json_str)
                    
                    # Check if it's classified as a map with reasonable confidence
                    is_map = analysis.get('is_map', False)
                    confidence = analysis.get('confidence', 0)
                    
                    if is_map and confidence >= 70:  # Only include high confidence maps
                        print(f"  ✓ Identified as a {analysis.get('map_type', 'map')} with {confidence}% confidence")
                        
                        # Add additional map information
                        img_data["is_map"] = True
                        img_data["map_type"] = analysis.get('map_type', 'unknown')
                        img_data["map_description"] = analysis.get('map_description', '')
                        img_data["map_confidence"] = confidence
                        
                        # Create a unique map filename based on page number and map type
                        map_type = analysis.get('map_type', 'map').lower()
                        map_filename = f"map_page{img_data['page_num']+1}_{map_type}.png"
                        map_path = os.path.join(self.output_dir, "maps", map_filename)
                        
                        # Save the map image directly to maps folder
                        img_data["image"].save(map_path)
                        
                        # Update image path to point to the saved map
                        img_data["map_filename"] = map_filename
                        img_data["map_path"] = map_path
                        
                        # Store the context for matching to encounters
                        if context_text:
                            img_data["context_text"] = context_text
                        
                        print(f"  Saved map to {map_filename}")
                        
                        # Add to our collection of RPG maps
                        rpg_maps.append(img_data)
                    else:
                        print(f"  ✗ Not identified as a map (confidence: {confidence}%)")
                        
                except Exception as e:
                    print(f"  Error parsing model response: {e}")
                    print(f"  Raw response: {response.text[:200]}...")
            
            except Exception as e:
                print(f"  Error classifying image: {e}")
        
        return rpg_maps
    
    def generate_embeddings(self, encounters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for each encounter description.
        
        Args:
            encounters (List[Dict[str, Any]]): List of encounters
            
        Returns:
            List[Dict[str, Any]]: Encounters with added embeddings
        """
        for encounter in encounters:
            # Get embedding for the encounter description
            try:
                embedding = self.embed_model.get_text_embedding(encounter["description"])
                encounter["embedding"] = embedding
            except Exception as e:
                print(f"Error generating embedding for {encounter['name']}: {e}")
                encounter["embedding"] = None
        
        return encounters
    
    def process_adventure(self, pdf_path: str) -> Dict[str, Any]:
        """
        Process a D&D adventure PDF.
        
        Args:
            pdf_path (str): Path to the PDF file
            
        Returns:
            Dict[str, Any]: Processed adventure data
        """
        # Extract text as markdown from PDF
        markdown_text = self.extract_text_from_pdf(pdf_path)
        
        # Extract and classify RPG maps from PDF
        rpg_maps = self.extract_images_from_pdf(pdf_path)
        
        # Identify encounters in the text
        encounters = self.identify_encounters(markdown_text)
        
        # Match maps to encounters using semantic analysis
        encounters = self.match_maps_to_encounters(encounters, rpg_maps, markdown_text)
        
        # Generate embeddings for encounters
        encounters = self.generate_embeddings(encounters)
        
        # Clean up temp directory
        temp_dir = os.path.join(self.output_dir, "temp")
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                print(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                print(f"Error removing temp directory: {e}")
        
        # Prepare output data
        adventure_name = os.path.splitext(os.path.basename(pdf_path))[0]
        
        # Collect all maps for reference
        all_maps = []
        for e in encounters:
            if e.get("map_filename"):
                map_info = {
                    "filename": e["map_filename"],
                    "type": e.get("map_type", "unknown"),
                    "description": e.get("map_description", ""),
                    "encounter_name": e["name"],
                    "page": e.get("map_page")
                }
                all_maps.append(map_info)
        
        output_data = {
            "adventure_name": adventure_name,
            "encounters": [
                {
                    "name": e["name"],
                    "description": e["description"],
                    "map_filename": e.get("map_filename"),
                    "map_type": e.get("map_type"),
                    "map_description": e.get("map_description"),
                    "embedding": e.get("embedding")
                }
                for e in encounters
            ],
            "maps": all_maps
        }
        
        # Save to JSON file
        output_path = os.path.join(self.output_dir, f"{adventure_name}_processed.json")
        
        # Save without embeddings for human-readable version
        human_readable = {
            "adventure_name": adventure_name,
            "encounters": [
                {
                    "name": e["name"],
                    "description": e["description"],
                    "map_filename": e.get("map_filename"),
                    "map_type": e.get("map_type"),
                    "map_description": e.get("map_description")
                }
                for e in encounters
            ],
            "maps": all_maps
        }
        
        with open(output_path.replace(".json", "_readable.json"), "w") as f:
            json.dump(human_readable, f, indent=2)
        
        # Save with embeddings for machine use
        with open(output_path, "w") as f:
            json.dump(output_data, f)
        
        return output_data
    
    def query_encounters(self, query: str, encounters: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Query encounters based on semantic similarity.
        
        Args:
            query (str): Query string
            encounters (List[Dict[str, Any]]): List of encounters with embeddings
            top_k (int): Number of results to return
            
        Returns:
            List[Dict[str, Any]]: Top similar encounters
        """
        # Get query embedding
        query_embedding = self.embed_model.get_text_embedding(query)
        
        # Calculate similarity with each encounter
        results = []
        for encounter in encounters:
            if encounter.get("embedding") is not None:
                # Calculate cosine similarity
                similarity = self._calculate_similarity(query_embedding, encounter["embedding"])
                results.append({
                    "encounter": encounter,
                    "similarity": similarity
                })
        
        # Sort by similarity and return top_k results
        results.sort(key=lambda x: x["similarity"], reverse=True)
        
        return [r["encounter"] for r in results[:top_k]]
    
    def _calculate_similarity(self, vec1, vec2) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            float: Cosine similarity
        """
        # Simple dot product for normalized vectors
        return sum(a * b for a, b in zip(vec1, vec2))

def main():
    """
    Main function to demonstrate the usage of the DnDAdventureProcessor.
    """
    # Check if OpenAI API key is set
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        print("Please set the OPENAI_API_KEY environment variable.")
        return
    
    # Path to the adventure PDF
    pdf_path = input("Enter path to D&D adventure PDF: ")
    
    if not os.path.exists(pdf_path):
        print(f"File not found: {pdf_path}")
        return
    
    # Process the adventure
    processor = DnDAdventureProcessor(openai_api_key)
    try:
        print(f"Processing {pdf_path}...")
        result = processor.process_adventure(pdf_path)
        print(f"Processing complete! Found {len(result['encounters'])} encounters.")
        print(f"Results saved in the 'output' directory.")
        
        # Demonstration of querying
        if result['encounters']:
            print("\nDemonstration of encounter querying:")
            query = input("Enter a query to find relevant encounters (e.g., 'dragon attack in a cave'): ")
            matches = processor.query_encounters(query, result['encounters'])
            
            print("\nTop matching encounters:")
            for i, match in enumerate(matches):
                print(f"{i+1}. {match['name']}")
                print(f"   Map: {match.get('map_filename', 'No map available')}")
                print(f"   Description snippet: {match['description'][:150]}...\n")
    except Exception as e:
        print(f"Error processing PDF: {e}")

if __name__ == "__main__":
    main()
