
import base64
import mimetypes
import os
from typing import List, Dict
from langchain_core.tools import tool, StructuredTool
from PIL import Image
import io

def _process_image_data(image: Image.Image) -> bytes:
    """Resize and compress image to ensure it fits in context/payload."""
    max_dimension = 1024  # Limit max dimension
    if max(image.size) > max_dimension:
        image.thumbnail((max_dimension, max_dimension))
    
    # Convert to RGB if needed (e.g. for JPEG saving)
    if image.mode in ('RGBA', 'P'):
        image = image.convert('RGB')
        
    img_byte_arr = io.BytesIO()
    # Use JPEG with reasonable quality for smaller payload
    image.save(img_byte_arr, format='JPEG', quality=85)
    return img_byte_arr.getvalue()

def get_image_data_uri(file_path: str) -> str:
    """
    Read a local image file, resize/compress it, and convert to a Data URI (base64).
    Helper function, not an LLM tool.
    """
    try:
        # Normalize path
        path = os.path.abspath(os.path.expanduser(file_path))
        
        if not os.path.exists(path):
            # Try relative to demo folder as a fallback convenience
            demo_path = os.path.abspath(os.path.join("demo/ocr_sample", file_path))
            if os.path.exists(demo_path):
                path = demo_path
            else:
                raise FileNotFoundError(f"File not found at {path}")
            
        # Open image with PIL
        if path.lower().endswith(('.heic', '.heif')):
            try:
                from pillow_heif import register_heif_opener
                register_heif_opener()
            except ImportError:
                raise ImportError("Please install 'pillow-heif' to support HEIC files")
        
        with Image.open(path) as img:
            # Resize and compress
            image_data = _process_image_data(img)
            mime_type = "image/jpeg"
            
        # Encode to base64
        encoded_string = base64.b64encode(image_data).decode('utf-8')
        
        print(f"✅ Image processed. Original: {path}, Mime: {mime_type}, Size: {len(encoded_string)} bytes")
            
        return f"data:{mime_type};base64,{encoded_string}"
        
    except Exception as e:
        raise RuntimeError(f"Error reading/processing file: {str(e)}")

@tool
def list_ocr_samples() -> str:
    """
    List available sample image files in the 'demo/ocr_sample' directory.
    Use this tool to help the user choose a file for OCR if they haven't specified one.
    """
    demo_dir = "demo/ocr_sample"
    try:
        if not os.path.exists(demo_dir):
            return "No sample directory found at demo/ocr_sample."
            
        files = [f for f in os.listdir(demo_dir) if os.path.isfile(os.path.join(demo_dir, f))]
        valid_extensions = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.heic', '.heif'}
        image_files = [f for f in files if os.path.splitext(f)[1].lower() in valid_extensions]
        
        if not image_files:
            return "No image files found in demo/ocr_sample."
            
        return "Available sample images:\n" + "\n".join([f"- {f}" for f in image_files])
        
    except Exception as e:
        return f"Error listing samples: {str(e)}"

def create_ocr_workflow_tool(remote_ocr_tool):
    """
    Factory function to create a smart OCR tool that handles local files + remote execution.
    
    Args:
        remote_ocr_tool: The LangChain tool instance for the remote MCP service.
        
    Returns:
        A StructuredTool that the Agent can use.
    """
    async def process_local_ocr(file_path: str) -> str:
        """
        Process a local image file for OCR using the remote DeepSeek engine.
        Automatically handles file reading, base64 conversion, and remote processing.
        """
        try:
            # 1. Read local file to Base64
            print(f"📄 Reading local file: {file_path}...")
            # Note: get_image_data_uri is sync, but fast for reasonable files. 
            # For production, run in executor.
            data_uri = get_image_data_uri(file_path)
            
            # 2. Call the remote tool directly
            print("🚀 Sending data to remote OCR server...")
            # Use async invoke
            result = await remote_ocr_tool.ainvoke({"image_url": data_uri})
            print(f"✅ Remote OCR finished. Result length: {len(str(result))} chars")
            return result
        except Exception as e:
            print(f"❌ Error in process_local_ocr: {e}")
            return f"Error processing local file: {str(e)}"

    return StructuredTool.from_function(
        coroutine=process_local_ocr,
        name="process_local_image_for_ocr",
        description="Use this tool to OCR a LOCAL image file. Provide the file path. It handles reading and remote processing automatically."
    )
