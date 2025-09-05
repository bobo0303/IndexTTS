#!/usr/bin/env python3
"""
Test script for the updated generate_audio endpoint with preprocessing functionality.

This script demonstrates how to use the new denoise and dereverb parameters
in the generate_audio API endpoint.
"""

import requests
import os
import argparse

def test_generate_audio_with_preprocessing(
    api_url="http://localhost:80",
    audio_file_path="audio/test.wav",
    text="Hello, this is a test audio generation with preprocessing.",
    denoise=False,
    dereverb=False,
    quality_first=True,
    max_text_tokens_per_sentence=100,
    sentences_bucket_max_size=4
):
    """
    Test the generate_audio endpoint with preprocessing options.
    
    Args:
        api_url (str): Base URL of the API server
        audio_file_path (str): Path to the audio prompt file
        text (str): Text to convert to speech
        denoise (bool): Whether to apply denoising preprocessing
        dereverb (bool): Whether to apply dereverberation preprocessing
        quality_first (bool): Whether to prioritize quality over speed
        max_text_tokens_per_sentence (int): Max tokens per sentence
        sentences_bucket_max_size (int): Max sentences per batch
    
    Returns:
        bool: True if test successful, False otherwise
    """
    
    endpoint = f"{api_url}/generate_audio"
    
    # Check if audio file exists
    if not os.path.exists(audio_file_path):
        print(f"Error: Audio file {audio_file_path} not found!")
        return False
    
    # Prepare the request
    try:
        with open(audio_file_path, 'rb') as audio_file:
            files = {
                'audio_prompt': ('test_audio.wav', audio_file, 'audio/wav')
            }
            
            data = {
                'quality_first': quality_first,
                'denoise': denoise,
                'dereverb': dereverb,
                'text_data': text,
                'max_text_tokens_per_sentence': max_text_tokens_per_sentence,
                'sentences_bucket_max_size': sentences_bucket_max_size
            }
            
            print(f"Testing generate_audio with:")
            print(f"  - Audio file: {audio_file_path}")
            print(f"  - Text: {text}")
            print(f"  - Denoise: {denoise}")
            print(f"  - Dereverb: {dereverb}")
            print(f"  - Quality first: {quality_first}")
            print(f"  - API URL: {endpoint}")
            print()
            
            # Send the request
            print("Sending request...")
            response = requests.post(endpoint, files=files, data=data, timeout=300)
            
            # Check response
            if response.status_code == 200:
                # Save the generated audio file
                output_filename = f"test_output_denoise_{denoise}_dereverb_{dereverb}.wav"
                output_path = os.path.join("audio", output_filename)
                
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                
                print(f"✅ Success! Generated audio saved to: {output_path}")
                print(f"   File size: {len(response.content)} bytes")
                return True
            else:
                print(f"❌ Error! Status code: {response.status_code}")
                print(f"   Response: {response.text}")
                return False
                
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_all_combinations(api_url="http://localhost:80", audio_file="audio/test.wav"):
    """Test all combinations of preprocessing options."""
    
    test_text = "Testing audio generation with different preprocessing options."
    
    combinations = [
        (False, False, "No preprocessing"),
        (True, False, "Denoise only"),
        (False, True, "Dereverb only"),
        (True, True, "Both denoise and dereverb")
    ]
    
    results = []
    
    print("=" * 60)
    print("Testing all preprocessing combinations")
    print("=" * 60)
    
    for denoise, dereverb, description in combinations:
        print(f"\n🧪 Test: {description}")
        print("-" * 40)
        
        success = test_generate_audio_with_preprocessing(
            api_url=api_url,
            audio_file_path=audio_file,
            text=test_text,
            denoise=denoise,
            dereverb=dereverb
        )
        
        results.append((description, success))
        
        if success:
            print("✅ PASSED")
        else:
            print("❌ FAILED")
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    for description, success in results:
        status = "PASS" if success else "FAIL"
        print(f"{description:<30} {status}")
        if success:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(results)} tests passed")
    
    return passed == len(results)

def main():
    parser = argparse.ArgumentParser(description="Test generate_audio with preprocessing")
    parser.add_argument("--url", default="http://localhost:80", 
                       help="API server URL (default: http://localhost:80)")
    parser.add_argument("--audio", default="audio/test.wav",
                       help="Path to audio prompt file (default: audio/test.wav)")
    parser.add_argument("--text", default="Hello, this is a test audio generation.",
                       help="Text to convert to speech")
    parser.add_argument("--denoise", action="store_true",
                       help="Enable denoising preprocessing")
    parser.add_argument("--dereverb", action="store_true", 
                       help="Enable dereverberation preprocessing")
    parser.add_argument("--test-all", action="store_true",
                       help="Test all preprocessing combinations")
    parser.add_argument("--quality-first", action="store_true", default=True,
                       help="Prioritize quality over speed (default: True)")
    
    args = parser.parse_args()
    
    if args.test_all:
        success = test_all_combinations(args.url, args.audio)
        exit(0 if success else 1)
    else:
        success = test_generate_audio_with_preprocessing(
            api_url=args.url,
            audio_file_path=args.audio,
            text=args.text,
            denoise=args.denoise,
            dereverb=args.dereverb,
            quality_first=args.quality_first
        )
        exit(0 if success else 1)

if __name__ == "__main__":
    main()
