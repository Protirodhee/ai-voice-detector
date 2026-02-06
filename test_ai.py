from gtts import gTTS

text = "Hello, this is an AI generated voice"

tts = gTTS(text=text, lang="en")

tts.save("test.mp3")

print("Done")
