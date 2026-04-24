import os
from dotenv import load_dotenv

load_dotenv()

from utils.audio import record_audio
from utils.stt import transcribe
from utils.llm import generate_response
from utils.tts import speak

PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompt.md")
RECORD_SECONDS = 10


def load_prompt(file_path: str) -> str:
    with open(file_path, "r") as f:
        return f.read()


def main():
    system_prompt = load_prompt(PROMPT_FILE)
    conversation = [{"role": "system", "content": system_prompt}]

    print("=== AI Interview Practice ===")
    print("Press Enter to start recording, speak your answer, then wait.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("Press Enter to record (or type 'quit'): ").strip().lower()

        if user_input == "quit":
            print("Ending interview session. Good luck!")
            break

        try:
            # Record and transcribe
            audio_path = record_audio(duration=RECORD_SECONDS)
            user_text = transcribe(audio_path)

            if not user_text.strip():
                print("Could not detect speech. Please try again.\n")
                os.remove(audio_path)
                continue

            print(f"\nYou said: {user_text}\n")

            # Add to conversation and get LLM response
            conversation.append({"role": "user", "content": user_text})
            print("Interviewer is thinking...")
            response = generate_response(conversation)
            conversation.append({"role": "assistant", "content": response})

            # Print and speak response
            print(f"\nInterviewer:\n{response}\n")
            speak(response)

        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as e:
            print(f"Error: {e}\n")
        finally:
            # Clean up audio file
            if "audio_path" in locals() and os.path.exists(audio_path):
                os.remove(audio_path)


if __name__ == "__main__":
    main()
