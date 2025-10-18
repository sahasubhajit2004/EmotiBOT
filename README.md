
import requests
import json
import time
import sys
import numpy as np
import cv2 
import subprocess
import os
from gtts import gTTS
import speech_recognition as sr
import threading

# --- Configuration (UPDATED FOR GEMINI) ---
# IMPORTANT: The script now attempts to load your API key from the environment variable GEMINI_API_KEY.
# If running locally, you MUST set this variable before running the script.
API_KEY = os.environ.get("GEMINI_API_KEY", "") 
API_URL_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
MODEL = "gemini-2.5-flash-preview-09-2025" 

# --- Audio Setup ---
TEMP_AUDIO_FILE = "response_audio.mp3"

class EmotionChatbot:
    """
    Standalone Python class encapsulating the emotion-aware chatbot logic,
    now using the Gemini API for responses.
    """
    def __init__(self):
        print(f"--- Emotion-Aware Standalone Chatbot Initialized ({MODEL}) ---")
        
        # Initialize hardware components (Camera/OpenCV)
        self.cap = self._initialize_hardware()

        # Chat history state
        self.chat_history = [
            ("model", "Hello! I'm your Standalone Chatbot, now powered by Gemini. How can I help you feel today?")
        ]
        
        # Speak the initial greeting
        self.speak_response(self.chat_history[-1][1])
        print("Chatbot ready. Start talking when prompted.")


    # --- Hardware and Helper Methods ---

    def speak_response(self, text):
        """Converts text to speech using gTTS and plays it via mplayer."""
        try:
            tts = gTTS(text=text, lang='en')
            tts.save(TEMP_AUDIO_FILE)
            print("[TTS] Speaking response via mplayer...")
            # Use threading to prevent audio playback from blocking the main loop too long
            def play_audio():
                # NOTE: subprocess.call requires 'mplayer' to be installed on the system (e.g., sudo apt install mplayer)
                subprocess.call(['mplayer', TEMP_AUDIO_FILE], 
                                stdout=subprocess.DEVNULL, 
                                stderr=subprocess.DEVNULL)
                os.remove(TEMP_AUDIO_FILE)

            audio_thread = threading.Thread(target=play_audio)
            audio_thread.start()
            audio_thread.join() # Wait for audio to finish speaking
            
        except Exception as e:
            print(f"[TTS Error] Could not generate or play audio: {e}")

    def capture_and_convert_speech(self):
        """Captures audio from the microphone and converts it to text."""
        r = sr.Recognizer()
        MIC_INDEX = 0 # Default index, adjust if needed
        
        try:
            # NOTE: Requires PyAudio to be installed correctly in the environment
            mic = sr.Microphone(device_index=MIC_INDEX)
        except Exception as e:
            print(f"[Mic Setup Error] Cannot initialize microphone (Index {MIC_INDEX}): {e}")
            return None

        print("\n[Mic] Listening... Speak now.")
        
        try:
            with mic as source:
                r.adjust_for_ambient_noise(source)
                # Listen for up to 5 seconds
                audio = r.listen(source, timeout=5, phrase_time_limit=5) 

            print("[Mic] Recognizing...")
            # NOTE: Requires 'flac' utility to be installed on the system for speech recognition
            text = r.recognize_google(audio)
            print(f"You said: {text}")
            return text
        
        except sr.WaitTimeoutError:
            print("[Mic Timeout] No speech detected.")
            return None
        except sr.UnknownValueError:
            print("[Mic Error] Could not understand audio. Try speaking louder or clearer.")
            return None
        except sr.RequestError as e:
            print(f"[Mic Error] Google Speech API connection failed: {e}.")
            return None
        except Exception as e:
            error_message = str(e)
            if "FLAC conversion utility not available" in error_message:
                print("[CRITICAL SETUP ERROR] The 'flac' utility is missing. Please install it.")
            else:
                print(f"[Mic Error] General audio capture error: {error_message}")
            return None

    def _initialize_hardware(self):
        """Initializes camera components."""
        print("--- Initializing Hardware (Placeholders) ---")
        cap = None
        CAMERA_INDEX = 0 
        
        try:
            cap = cv2.VideoCapture(CAMERA_INDEX)

            if not cap.isOpened():
                print(f"Camera index {CAMERA_INDEX} failed. Trying index 1 (USB).")
                CAMERA_INDEX = 1
                cap = cv2.VideoCapture(CAMERA_INDEX)
                
                if not cap.isOpened():
                    print("All camera attempts failed. Emotion detection will be simulated.")
                    cap = None
            
            if cap is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                time.sleep(2) 
                for _ in range(5): cap.read() 
                print(f"Camera initialized successfully on index {CAMERA_INDEX}.")
            else:
                print("Camera failed to initialize via OpenCV. Emotion detection will be simulated.")

        except Exception as e:
            print(f"Camera init error: {e}")
            cap = None

        print("\n-- AUDIO/TTS GUIDANCE --")
        print("Microphone and speaker functions are now enabled.")
        print("-------------------------------------------------")
        return cap 

    def get_realtime_emotion(self):
        """SIMULATED: A placeholder function for emotion detection."""
        
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read() 
            if ret:
                pass

        emotion = np.random.choice(
            ['happy', 'neutral', 'confused', 'sad', 'angry'], 
            p=[0.35, 0.40, 0.10, 0.10, 0.05]
        )

        if self.cap is None or not (self.cap and self.cap.isOpened()):
            print("[SIMULATION] Camera not active. Emotion is randomly generated.")
        else:
            print("[SIMULATION] Camera frame captured successfully, but emotion detection is simulated.")
                
        return emotion

    def simulate_local_response(self, detected_emotion, user_text):
        """Provides a hardcoded, supportive response when the external API fails."""
        responses = {
            'happy': "That's wonderful! I can see that happiness shining through. What's been the best part of your day so far?",
            'sad': "I hear a hint of sadness in your tone. It's totally okay to feel that way. Would you like to talk about what's on your mind?",
            'angry': "It sounds like you're feeling really frustrated right now. I'm here to listen if you need to vent, just take a deep breath first.",
            'confused': "I sense a bit of confusion. Don't worry, we can figure this out together. Tell me the one thing that's currently puzzling you the most.",
            'neutral': "You sound calm and steady. What's on your mind today? I'm ready to chat about anything."
        }
        
        base_response = responses.get(detected_emotion, "I'm not quite sure how you're feeling, but I'm ready to listen.")

        print(f"[LOCAL FALLBACK] Using simulated response for {detected_emotion.upper()}.")
        return base_response

    def get_chatbot_response(self, user_text, detected_emotion):
        """
        Attempts to connect to the Gemini API with Google Search grounding and falls back to a local simulated response on failure.
        """
        # --- Gemini API Setup ---
        system_instruction = (
            "You are an empathetic, supportive, and non-judgemental conversational partner. "
            "Your replies should be concise, helpful, and maintain a supportive tone. "
            "Do not use markdown formatting. "
            "You MUST keep your responses short, under 3 sentences. "
            f"The user's currently detected emotion is: {detected_emotion}. Use this to tailor your supportive reply."
        )

        # Convert chat history to Gemini format (alternating roles)
        gemini_contents = []
        for role, text in self.chat_history:
            gemini_role = "model" if role == "model" else "user"
            gemini_contents.append({"role": gemini_role, "parts": [{"text": text}]})
        
        # Append current user query
        gemini_contents.append({"role": "user", "parts": [{"text": user_text}]})

        payload = {
            "contents": gemini_contents,
            
            # Enable Google Search grounding for real-time information (e.g., weather)
            "tools": [{"google_search": {}}], 

            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "config": {
                "temperature": 0.7, 
                "maxOutputTokens": 150
            }
        }
        
        full_url = f'{API_URL_BASE}{MODEL}:generateContent?key={API_KEY}'

        max_retries = 3
        delay = 1 

        for attempt in range(max_retries):
            try:
                print(f"[{MODEL}] Thinking... (Attempt {attempt + 1})")
                
                response = requests.post(full_url, json=payload, timeout=30)
                response.raise_for_status() 

                result = response.json()
                
                candidate = result.get('candidates', [{}])[0]
                
                # Check for generated text
                if (candidate and candidate.get('content') and 
                    candidate['content'].get('parts') and 
                    candidate['content']['parts'][0].get('text')):
                    
                    gemini_response = candidate['content']['parts'][0]['text'].strip()
                    
                    # Optional: Print grounding sources if available
                    grounding = candidate.get('groundingMetadata', {}).get('groundingAttributions', [])
                    if grounding:
                        print(f"[Grounding] Used {len(grounding)} source(s).")
                    
                    return gemini_response
                
                error_message = result.get('error', {}).get('message', 'Unknown API Error')
                print(f"API Error Response: {error_message}")
                break 

            except requests.exceptions.RequestException as e:
                print(f"API Request Failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    delay *= 2
                else:
                    print(f"Failed to get response after multiple retries. Last error: {e}")
                    break
            except json.JSONDecodeError:
                print("Error: Could not decode JSON response from the API.")
                break
            except KeyError:
                print("Error: Unexpected structure in Gemini API response.")
                break
        
        # --- FALLBACK: Use the local simulated response if API call or retries fail ---
        return self.simulate_local_response(detected_emotion, user_text)

    # --- Main Conversation Loop ---
    def run(self):
        """The main conversation loop."""
        try:
            while True:
                print("="*50)
                
                current_emotion = self.get_realtime_emotion()
                print(f"System Detected Emotion: {current_emotion.upper()}")

                # Try Voice Input
                user_input = self.capture_and_convert_speech()

                if user_input is None:
                    # If voice fails, prompt for keyboard input
                    user_input = input("...or type your response (Type 'exit' to quit): ").strip()

                if not user_input or user_input.lower() in ['quit', 'exit']:
                    print("Shutting down chatbot on user command.")
                    break

                print(f"\nUser Input: {user_input}")

                chatbot_response = self.get_chatbot_response(user_input, current_emotion)

                # Speak the response (TTS)
                print(f"\n[Chatbot]: {chatbot_response}")
                self.speak_response(chatbot_response)

                # Update History
                self.chat_history.append(("user", user_input))
                self.chat_history.append(("model", chatbot_response))

        except KeyboardInterrupt:
            print("\nChatbot stopped by keyboard interrupt.")
        finally:
            self.cleanup()

    def cleanup(self):
        """Cleanup function called when the chatbot is destroyed."""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        if os.path.exists(TEMP_AUDIO_FILE):
            os.remove(TEMP_AUDIO_FILE)
        print("Chatbot cleanup complete. Goodbye!")


def main():
    if not API_KEY and __name__ == '__main__':
        print("\n[ALERT] API_KEY is currently empty. Responses will fail with a 403 or 401 error.")
        print("You must set the GEMINI_API_KEY environment variable before running.")
        
    chatbot = EmotionChatbot()
    chatbot.run()

if __name__ == '__main__':
    main()
