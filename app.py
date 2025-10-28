import os
import gradio as gr
import base64
import google.generativeai as genai
import speech_recognition as sr
from pydub import AudioSegment

# Configure API key
if "GOOGLE_API_KEY" not in os.environ:
    raise ValueError("GOOGLE_API_KEY not found in environment.")
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

model = genai.GenerativeModel("gemini-2.0-flash")

def read_image(image_path):
    with open(image_path, "rb") as f:
        return f.read()

def transcribe_audio(audio_path):
    recognizer = sr.Recognizer()
    try:
        # Convert audio to WAV (SpeechRecognition works best with WAV)
        audio = AudioSegment.from_file(audio_path)
        wav_path = "/tmp/temp.wav"
        audio.export(wav_path, format="wav")

        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
        return text
    except Exception as e:
        return f"[Error in transcription: {e}]"

def generate_response(user_text, image):
    parts = []

    if user_text.strip():
        parts.append(user_text)

    if image:
        img_data = read_image(image)
        mime_type = "image/png" if image.lower().endswith(".png") else "image/jpeg"
        parts.append({
            "mime_type": mime_type,
            "data": img_data
        })

    try:
        response = model.generate_content(parts)
        return response.text
    except Exception as e:
        return f"❌ Error: {str(e)}"

def chat_logic(text_input, audio_input, image_input, chat_history):
    user_text = text_input or ""
    if audio_input:
        # audio_input is a filepath string
        audio_text = transcribe_audio(audio_input)
        if "[Error" not in audio_text:
            user_text = f"{user_text} {audio_text}".strip()
        else:
            user_text = audio_text

    response = generate_response(user_text, image_input)

    # ✅ Use dict format for gr.Chatbot(type="messages")
    chat_history.append({"role": "user", "content": user_text})
    chat_history.append({"role": "assistant", "content": response})

    return chat_history, "", None, None


def clear_chat():
    return [], "", None, None

with gr.Blocks(title="Gemini Vision Chatbot with Audio") as demo:
    gr.Markdown("## 🤖 Gemini Pro Vision Chatbot (Text + Image + Audio)")

    chatbot = gr.Chatbot(type="messages")  # ✅ fixed

    with gr.Row():
        txt_input = gr.Textbox(label="Enter your message", interactive=True)
        audio_input = gr.Audio(type="filepath", label="Record or upload audio")  # ✅ fixed
        image_input = gr.Image(type="filepath", label="Upload an image (optional)")

    submit_btn = gr.Button("Send")
    clear_btn = gr.Button("Clear")

    submit_btn.click(chat_logic, [txt_input, audio_input, image_input, chatbot], [chatbot, txt_input, audio_input, image_input])
    txt_input.submit(chat_logic, [txt_input, audio_input, image_input, chatbot], [chatbot, txt_input, audio_input, image_input])
    clear_btn.click(clear_chat, [], [chatbot, txt_input, audio_input, image_input])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
