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
        Extract text from a PDF file.
        
        Args:
            pdf_path (str): Path to the PDF file
            
        Returns:
            str: Extracted text
        """
        doc = fitz.open(pdf_path)
        text = ""
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text += page.get_textpage().extractText()
            
        return text
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract images from a PDF file using multiple methods for better coverage.
        
        Args:
            pdf_path (str): Path to the PDF file
            
        Returns:
            List[Dict[str, Any]]: List of image dictionaries with page_num, image, and score keys
        """
        images = []
        
        # Create temp directory if it doesn't exist
        temp_dir = os.path.join(self.output_dir, "temp")
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)
            
        # Method 1: Use direct file operations with external command
        try:
            # Try using pdftoppm from poppler (commonly available on many systems)
            import shutil
            import subprocess
            
            # Check if pdftoppm is installed
            pdftoppm_available = shutil.which("pdftoppm") is not None
            
            if pdftoppm_available:
                print("Using pdftoppm to extract page images...")
                
                # Create a temporary directory for page images
                import tempfile
                temp_out_dir = tempfile.mkdtemp(dir=temp_dir)
                
                # Use pdftoppm to convert PDF pages to PNG images
                output_prefix = os.path.join(temp_out_dir, "page")
                
                # Run the command with a higher resolution for better quality
                subprocess.run(
                    ["pdftoppm", "-png", "-r", "200", pdf_path, output_prefix],
                    check=True
                )
                
                # Process the generated PNG files
                png_files = [f for f in os.listdir(temp_out_dir) if f.endswith('.png')]
                png_files.sort()  # Ensure they're in order
                
                print(f"  Generated {len(png_files)} page images")
                
                for i, filename in enumerate(png_files):
                    # Extract page number from filename (page-01.png -> 0)
                    try:
                        # Assuming filenames like page-01.png, page-02.png, etc.
                        page_num = int(filename.split('-')[1].split('.')[0]) - 1
                    except (IndexError, ValueError):
                        # Fallback to the index in the sorted list
                        page_num = i
                    
                    filepath = os.path.join(temp_out_dir, filename)
                    img = Image.open(filepath)
                    width, height = img.size
                    
                    print(f"  Processed page {page_num+1} as image: {width}x{height}")
                    
                    # Add this image to our collection
                    images.append({
                        "page_num": page_num,
                        "image": img,
                        "score": width * height,  # Full-page images have high score
                        "type": "page"
                    })
            else:
                print("pdftoppm not found, trying alternative methods")
        except Exception as e:
            print(f"Error with pdftoppm extraction: {e}")
        
        # Method 2: If pdftoppm failed or isn't available, try PyMuPDF for embedded images
        if not images:
            try:
                print("Trying PyMuPDF embedded image extraction...")
                doc = fitz.open(pdf_path)
                
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    
                    # Extract embedded images
                    try:
                        image_list = page.get_images(full=True)
                        
                        for img_index, img in enumerate(image_list):
                            try:
                                xref = img[0]
                                base_image = doc.extract_image(xref)
                                
                                if base_image:
                                    image_bytes = base_image["image"]
                                    
                                    # Skip very small images (likely icons or decorations)
                                    if len(image_bytes) < 5000:  # Skip images smaller than ~5KB
                                        continue
                                    
                                    # Convert bytes to PIL Image
                                    image = Image.open(BytesIO(image_bytes))
                                    
                                    # Calculate a "map score" based on size (maps are typically larger)
                                    width, height = image.size
                                    size_score = width * height
                                    
                                    # Skip very small images by pixel dimensions
                                    if width < 100 or height < 100:
                                        continue
                                    
                                    print(f"  Found image on page {page_num+1}: {width}x{height} pixels")
                                    
                                    images.append({
                                        "page_num": page_num,
                                        "image": image,
                                        "score": size_score,
                                        "type": "embedded"
                                    })
                            except Exception as e:
                                print(f"  Error extracting image {img_index} from page {page_num+1}: {e}")
                    except Exception as e:
                        print(f"  Error getting images from page {page_num+1}: {e}")
                        
            except Exception as e:
                print(f"Error with PyMuPDF extraction: {e}")
        
                
        print(f"Found {len(images)} potential map images")
        
        # Clean up temporary files
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as e:
            print(f"Error cleaning up temp files: {e}")
                
        return images
        
        print(f"Found {len(images)} potential map images")
        return images
    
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
        
        # If we didn't find any encounters with patterns, try a section-based approach
        if not encounters:
            print("Using section-based encounter detection...")
            
            # Look for numbered sections that might be encounters
            section_pattern = r"(\d+\.\s+)(.*?)(?=\n\d+\.\s+|\Z)"
            section_matches = re.finditer(section_pattern, text, re.DOTALL)
            
            for match in section_matches:
                section_title = match.group(2).strip().split('\n')[0]
                section_content = match.group(0)[match.group(1).__len__():]
                
                # If this section has a reasonable amount of content, treat it as an encounter
                if len(section_content) > 100:
                    encounters.append({
                        "name": section_title,
                        "description": section_content,
                        "chunk_index": 0,  # We don't have chunk info in this method
                        "full_chunk": section_content[:500],  # Use part of the content as the full chunk
                    })
        
        print(f"Identified {len(encounters)} potential encounters")
        return encounters
    
    def match_maps_to_encounters(self, encounters: List[Dict[str, Any]], 
                                images: List[Dict[str, Any]], 
                                text: str) -> List[Dict[str, Any]]:
        """
        Attempt to match maps to encounters based on proximity and content analysis.
        
        Args:
            encounters (List[Dict[str, Any]]): List of identified encounters
            images (List[Dict[str, Any]]): List of extracted images
            text (str): Full text of the PDF
            
        Returns:
            List[Dict[str, Any]]: Encounters with matched map information
        """
        # Split the text into pages to estimate page numbers for encounters
        pages = text.split("\f")  # Form feed character typically separates pages
        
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
            
            # Find images near this encounter's page
            nearby_images = []
            for img_data in images:
                # Consider images within a few pages of the encounter
                page_num = img_data["page_num"]
                if abs(page_num - encounter["estimated_page"]) <= 3:
                    nearby_images.append(img_data)
            
            # If we found nearby images, attach the best one to the encounter
            if nearby_images:
                # First prioritize by proximity to the encounter page
                nearby_images.sort(key=lambda x: abs(x["page_num"] - encounter["estimated_page"]))
                
                # Take the top 3 closest images
                closest_images = nearby_images[:3]
                
                # Then sort these by score (higher is better)
                closest_images.sort(key=lambda x: x["score"], reverse=True)
                
                # Take the highest scoring image among the closest ones
                best_image = closest_images[0]
                
                # Create a clean filename based on encounter name
                clean_name = re.sub(r'[^\w\s-]', '', encounter['name'].lower())
                clean_name = re.sub(r'[-\s]+', '_', clean_name)
                
                # Save the image to a file
                map_filename = f"map_{clean_name}.png"
                map_path = os.path.join(self.output_dir, "maps", map_filename)
                best_image["image"].save(map_path)
                
                print(f"Saved map for encounter '{encounter['name']}' from page {best_image['page_num']+1}")
                
                # Add map info to the encounter
                encounter["map_filename"] = map_filename
                encounter["map_page"] = best_image["page_num"]
                encounter["map_type"] = best_image["type"]
            else:
                print(f"No suitable map found for encounter '{encounter['name']}'")
            
            # Clean up the encounter object by removing temporary fields
            encounter.pop("chunk_index", None)
            encounter.pop("full_chunk", None)
            encounter.pop("estimated_page", None)
        
        return encounters
    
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
        # Extract text and images from PDF
        text = self.extract_text_from_pdf(pdf_path)
        images = self.extract_images_from_pdf(pdf_path)
        
        # Identify encounters in the text
        encounters = self.identify_encounters(text)
        
        # Match maps to encounters
        encounters = self.match_maps_to_encounters(encounters, images, text)
        
        # Generate embeddings for encounters
        encounters = self.generate_embeddings(encounters)
        
        # Prepare output data
        adventure_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_data = {
            "adventure_name": adventure_name,
            "encounters": [
                {
                    "name": e["name"],
                    "description": e["description"],
                    "map_filename": e.get("map_filename"),
                    "embedding": e.get("embedding")
                }
                for e in encounters
            ]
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
                    "map_filename": e.get("map_filename")
                }
                for e in encounters
            ]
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
