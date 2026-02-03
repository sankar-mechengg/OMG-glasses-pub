"""
OMG Video Processing Script - Object Detection and Tracking
============================================================
This script processes videos using Grounding DINO for zero-shot object detection.
It detects specified objects, draws bounding boxes, and marks their centroids.

Features:
- Batch processing of multiple video files
- Zero-shot object detection using Grounding DINO
- Visual annotations (bounding boxes, labels, centroids)
- Progress tracking with tqdm
- GPU acceleration support

Date: October 2025
"""

# ============================================================================
# IMPORTS
# ============================================================================
# Standard library imports
import os
import glob
from pathlib import Path

# Computer vision and image processing
import cv2
from PIL import Image

# Deep learning and transformers
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# Utilities
from tqdm import tqdm

#ignore warnings
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
# Directory paths
INPUT_VIDEO_DIR = "./OMG Recordings/OMG-Patients"      # Directory containing input videos
OUTPUT_VIDEO_DIR = "./Processed Recordings/OMG-Patients"           # Directory for processed videos
VIDEO_FILE_PATTERN = "*.mp4"                          # Pattern to match video files

# Model configuration
MODEL_ID = "IDEA-Research/grounding-dino-tiny"        # Hugging Face model identifier
DETECTION_PROMPT = "black circle round"               # Object detection prompt (comma-separated for multiple objects)
CONFIDENCE_THRESHOLD = 0.40                           # Minimum confidence score for detections (0.0 to 1.0)

# Visual annotation settings
BBOX_COLOR = (0, 255, 0)                              # Bounding box color (BGR: Green)
BBOX_THICKNESS = 2                                    # Bounding box line thickness
CENTROID_COLOR = (0, 0, 255)                          # Centroid marker color (BGR: Red)
CENTROID_RADIUS = 5                                   # Centroid marker radius in pixels
TEXT_COLOR = (0, 255, 0)                              # Label text color (BGR: Green)
TEXT_THICKNESS = 2                                    # Label text thickness
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX                  # Font for label text
TEXT_SCALE = 0.5                                      # Font scale for label text

# Video output settings
VIDEO_CODEC = 'mp4v'                                  # Output video codec


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def ensure_output_directory(directory_path):
    """
    Create output directory if it doesn't exist.
    
    Args:
        directory_path (str): Path to the directory to create
    """
    Path(directory_path).mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory ready: {directory_path}")


def get_video_files(input_dir, pattern="*.mp4"):
    """
    Get list of all video files in the input directory.
    
    Args:
        input_dir (str): Directory containing input videos
        pattern (str): File pattern to match (default: "*.mp4")
    
    Returns:
        list: List of video file paths
    """
    search_path = os.path.join(input_dir, pattern)
    video_files = glob.glob(search_path)
    
    if not video_files:
        print(f"⚠ Warning: No video files found matching pattern '{pattern}' in '{input_dir}'")
    else:
        print(f"✓ Found {len(video_files)} video file(s) to process")
    
    return sorted(video_files)


def generate_output_path(input_path, output_dir):
    """
    Generate output file path based on input filename.
    
    Args:
        input_path (str): Path to input video file
        output_dir (str): Directory for output videos
    
    Returns:
        str: Path for output video file
    """
    input_filename = Path(input_path).stem  # Get filename without extension
    output_filename = f"{input_filename}_Processed.mp4"
    return os.path.join(output_dir, output_filename)


def initialize_video_capture(video_path):
    """
    Initialize video capture and retrieve video properties.
    
    Args:
        video_path (str): Path to input video file
    
    Returns:
        tuple: (capture_object, width, height, fps, total_frames) or (None, None, None, None, None) on failure
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"✗ Error: Could not open video file '{video_path}'")
        return None, None, None, None, None
    
    # Extract video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"  Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    return cap, width, height, fps, total_frames


def initialize_video_writer(output_path, fps, width, height, codec='mp4v'):
    """
    Initialize video writer for output video.
    
    Args:
        output_path (str): Path for output video file
        fps (int): Frames per second
        width (int): Video frame width
        height (int): Video frame height
        codec (str): Four-character codec code (default: 'mp4v')
    
    Returns:
        cv2.VideoWriter: Video writer object
    """
    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return out


def process_frame_with_model(frame, processor, model, text_labels, device):
    """
    Run object detection inference on a single frame.
    
    Args:
        frame (numpy.ndarray): Input frame in BGR format
        processor: Hugging Face processor for the model
        model: Grounding DINO model
        text_labels (list): Formatted text labels for detection
        device (str): Device to run inference on ('cuda' or 'cpu')
    
    Returns:
        dict: Detection results containing scores, labels, and boxes
    """
    # Convert BGR (OpenCV) to RGB (PIL) format
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # Prepare inputs for the model
    inputs = processor(images=pil_image, text=text_labels, return_tensors="pt").to(device)
    
    # Run inference without gradient computation (faster)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process the outputs to get bounding boxes and labels
    results = processor.post_process_grounded_object_detection(
        outputs, 
        inputs.input_ids, 
        target_sizes=[pil_image.size[::-1]]
    )
    
    return results[0]


def draw_detections_on_frame(frame, detection_result, confidence_threshold):
    """
    Draw bounding boxes, labels, and centroids on the frame for detected objects.
    
    Args:
        frame (numpy.ndarray): Input frame to draw on (modified in-place)
        detection_result (dict): Detection results from the model
        confidence_threshold (float): Minimum confidence score to visualize
    
    Returns:
        numpy.ndarray: Frame with annotations (same as input, modified in-place)
    """
    # Iterate through all detections
    for score, label, box in zip(
        detection_result["scores"], 
        detection_result["labels"], 
        detection_result["boxes"]
    ):
        # Only process detections above confidence threshold
        if score >= confidence_threshold:
            # Extract bounding box coordinates
            x1, y1, x2, y2 = map(int, box.tolist())
            
            # Draw bounding box rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)
            
            # Draw label text with confidence score
            label_text = f"{label}: {score:.2f}"
            cv2.putText(
                frame, 
                label_text, 
                (x1, y1 - 10),
                TEXT_FONT, 
                TEXT_SCALE, 
                TEXT_COLOR, 
                TEXT_THICKNESS
            )
            
            # Calculate centroid coordinates
            center_x = x1 + (x2 - x1) // 2
            center_y = y1 + (y2 - y1) // 2
            
            # Draw centroid marker (filled circle)
            cv2.circle(
                frame, 
                (center_x, center_y), 
                radius=CENTROID_RADIUS, 
                color=CENTROID_COLOR, 
                thickness=-1  # -1 fills the circle
            )
    
    return frame


def process_single_video(video_path, output_path, processor, model, text_labels, device):
    """
    Process a single video file with object detection.
    
    Args:
        video_path (str): Path to input video file
        output_path (str): Path for output video file
        processor: Hugging Face processor for the model
        model: Grounding DINO model
        text_labels (list): Formatted text labels for detection
        device (str): Device to run inference on ('cuda' or 'cpu')
    
    Returns:
        bool: True if processing succeeded, False otherwise
    """
    # Initialize video capture
    cap, width, height, fps, total_frames = initialize_video_capture(video_path)
    
    if cap is None:
        return False
    
    # Initialize video writer for output
    out = initialize_video_writer(output_path, fps, width, height, VIDEO_CODEC)
    
    try:
        # Process each frame with progress bar
        for _ in tqdm(range(total_frames), desc=f"  Processing {Path(video_path).name}"):
            ret, frame = cap.read()
            
            # Break if no more frames
            if not ret:
                break
            
            # Run object detection on current frame
            detection_result = process_frame_with_model(
                frame, processor, model, text_labels, device
            )
            
            # Draw annotations on frame
            annotated_frame = draw_detections_on_frame(
                frame, detection_result, CONFIDENCE_THRESHOLD
            )
            
            # Write annotated frame to output video
            out.write(annotated_frame)
        
        print(f"  ✓ Successfully processed: {Path(video_path).name}")
        return True
        
    except Exception as e:
        print(f"  ✗ Error processing video: {e}")
        return False
        
    finally:
        # Clean up resources
        cap.release()
        out.release()


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Main execution function - orchestrates the entire video processing pipeline.
    """
    print("=" * 80)
    print("OMG VIDEO PROCESSING - BATCH OBJECT DETECTION")
    print("=" * 80)
    print()
    
    # -------------------------------------------------------------------------
    # Step 1: Model Initialization
    # -------------------------------------------------------------------------
    print("[1/4] Loading Grounding DINO model...")
    
    # Determine compute device (GPU if available, otherwise CPU)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Using device: {device.upper()}")
    
    # Load pre-trained model and processor from Hugging Face
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(device)
    print("  ✓ Model loaded successfully")
    print()
    
    # Prepare text labels for object detection
    text_labels = [[label.strip() for label in DETECTION_PROMPT.split(",")]]
    print(f"  Detection prompt: '{DETECTION_PROMPT}'")
    print(f"  Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print()
    
    # -------------------------------------------------------------------------
    # Step 2: Setup Output Directory
    # -------------------------------------------------------------------------
    print("[2/4] Setting up output directory...")
    ensure_output_directory(OUTPUT_VIDEO_DIR)
    print()
    
    # -------------------------------------------------------------------------
    # Step 3: Discover Input Videos
    # -------------------------------------------------------------------------
    print("[3/4] Discovering input videos...")
    video_files = get_video_files(INPUT_VIDEO_DIR, VIDEO_FILE_PATTERN)
    
    if not video_files:
        print("✗ No videos to process. Exiting.")
        return
    print()
    
    # -------------------------------------------------------------------------
    # Step 4: Process All Videos
    # -------------------------------------------------------------------------
    print("[4/4] Processing videos...")
    print()
    
    successful_count = 0
    failed_count = 0
    
    # Iterate through all discovered video files
    for idx, video_path in enumerate(video_files, start=1):
        print(f"Processing video {idx}/{len(video_files)}: {Path(video_path).name}")
        
        # Generate output path for current video
        output_path = generate_output_path(video_path, OUTPUT_VIDEO_DIR)
        
        # Process the video
        success = process_single_video(
            video_path, output_path, processor, model, text_labels, device
        )
        
        if success:
            successful_count += 1
            print(f"  Output saved to: {output_path}")
        else:
            failed_count += 1
        
        print()
    
    # -------------------------------------------------------------------------
    # Final Summary
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)
    print(f"Total videos processed: {len(video_files)}")
    print(f"  ✓ Successful: {successful_count}")
    if failed_count > 0:
        print(f"  ✗ Failed: {failed_count}")
    print(f"Output directory: {OUTPUT_VIDEO_DIR}")
    print("=" * 80)


# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    main()