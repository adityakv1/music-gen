from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM
from PIL import Image
import torch
import os

# ----------------------------
# PART 1: IMAGE → CAPTION
# ----------------------------
# Check if the image file exists
if not os.path.exists("cutiro.jpeg"):
    print("Error: The image file 'cutiro.jpeg' was not found.")
    print("Please make sure the image is in the same directory as this script.")
else:
    # Load BLIP model
    print("Loading BLIP image captioning model...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    # Load image
    raw_image = Image.open("monalisaaaaa.jpeg").convert("RGB")

    # Generate caption
    print("Generating caption for the image...")
    inputs = processor(raw_image, return_tensors="pt")
    out = blip_model.generate(**inputs)
    description = processor.decode(out[0], skip_special_tokens=True)

    print("Generated caption:", description)

    # ----------------------------
    # PART 2: CAPTION → MUSIC
    # ----------------------------
    # Load text-to-music model
    print("Loading text-to-music model...")
    tokenizer = AutoTokenizer.from_pretrained('sander-wood/text-to-music')
    music_model = AutoModelForSeq2SeqLM.from_pretrained('sander-wood/text-to-music')

    # Use BLIP caption as input text and add musical instructions
    text = description + " guitar and drum beats"

    # Tokenize input
    input_ids = tokenizer(text, return_tensors='pt', truncation=True)['input_ids']

    # Generate sequence using the model's built-in generate method
    print("Generating music from the caption...")
    output_ids = music_model.generate(
        input_ids,
        max_length=1024,
        do_sample=True,
        top_p=0.9,
        temperature=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id
    )

    # Convert generated sequence into ABC notation (music text)
    tune = "X:1\n"
    tune += tokenizer.decode(output_ids[0], skip_special_tokens=True)

    print("\nGenerated Music (ABC notation):\n")
    print(tune)
