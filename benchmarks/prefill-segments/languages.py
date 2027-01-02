#!/usr/bin/env python3
"""Prompt and writing speed in 20 languages on the same messages, and greedy replies to compare between engines.

The texts are the translations inside Google Chrome, read from a copy installed on macOS. They are not in this repository.

  python3 benchmarks/prefill-segments/languages.py texts TEXTS.json          # on a Mac with Chrome
  PORT=8888 python3 benchmarks/prefill-segments/languages.py LABEL TEXTS.json

Columns: label, phase, language, prompt tokens, reply tokens, seconds, tokens a second, hash of the reply. Phases: read (32K-token
prompts, one-token reply), write (a 300-token story), reply (16K tokens retold in 200). Compare the hashes with DRAFTS=0 and no other client.
"""
import csv
import glob
import hashlib
import json
import re
import struct
import sys
import time
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
LANGUAGES = {"English": "en", "Chinese": "zh_CN", "Hindi": "hi", "Spanish": "es", "Arabic": "ar", "French": "fr", "Bengali": "bn",
             "Portuguese": "pt_BR", "Indonesian": "id", "Urdu": "ur", "Russian": "ru", "German": "de", "Japanese": "ja", "Marathi": "mr",
             "Vietnamese": "vi", "Telugu": "te", "Swahili": "sw", "Turkish": "tr", "Tagalog": "fil", "Tamil": "ta"}
ASK = {  # (write a story, retell the text)
    "English": ("Write a long detailed story about a winter trip to a mountain lake.", "Retell the text above in ten sentences."),
    "Chinese": ("请写一篇详细的长篇故事，讲述一次冬天去高山湖泊的旅行。", "请用十句话复述上面的内容。"),
    "Hindi": ("सर्दियों में एक पहाड़ी झील की यात्रा के बारे में एक लंबी और विस्तृत कहानी लिखिए।", "ऊपर दिए गए पाठ को दस वाक्यों में अपने शब्दों में बताइए।"),
    "Spanish": ("Escribe un relato largo y detallado sobre un viaje de invierno a un lago de montaña.", "Resume el texto anterior en diez frases."),
    "Arabic": ("اكتب قصة طويلة ومفصلة عن رحلة شتوية إلى بحيرة جبلية.", "أعد سرد النص أعلاه في عشر جمل."),
    "French": ("Écris un récit long et détaillé d'un voyage d'hiver vers un lac de montagne.", "Résume le texte ci-dessus en dix phrases."),
    "Bengali": ("শীতকালে একটি পাহাড়ি হ্রদে ভ্রমণ নিয়ে একটি দীর্ঘ ও বিস্তারিত গল্প লিখুন।", "উপরের লেখাটি দশটি বাক্যে নিজের ভাষায় বলুন।"),
    "Portuguese": ("Escreva uma história longa e detalhada sobre uma viagem de inverno a um lago de montanha.", "Reconte o texto acima em dez frases."),
    "Indonesian": ("Tulis cerita panjang dan terperinci tentang perjalanan musim dingin ke sebuah danau pegunungan.", "Ceritakan kembali teks di atas dalam sepuluh kalimat."),
    "Urdu": ("سردیوں میں ایک پہاڑی جھیل کے سفر کے بارے میں ایک طویل اور تفصیلی کہانی لکھیں۔", "اوپر دیے گئے متن کو دس جملوں میں اپنے الفاظ میں بیان کریں۔"),
    "Russian": ("Напиши длинный подробный рассказ о зимней поездке к горному озеру.", "Перескажи текст выше в десяти предложениях."),
    "German": ("Schreibe eine lange, ausführliche Geschichte über eine Winterreise zu einem Bergsee.", "Gib den obigen Text in zehn Sätzen wieder."),
    "Japanese": ("冬に山の湖を訪れる旅について、長く詳しい物語を書いてください。", "上の文章を十文で要約してください。"),
    "Marathi": ("हिवाळ्यात डोंगरातील तलावाच्या सहलीबद्दल एक मोठी आणि सविस्तर गोष्ट लिहा.", "वरील मजकूर दहा वाक्यांत तुमच्या शब्दांत सांगा."),
    "Vietnamese": ("Hãy viết một câu chuyện dài và chi tiết về chuyến đi mùa đông đến một hồ trên núi.", "Hãy kể lại văn bản trên trong mười câu."),
    "Telugu": ("శీతాకాలంలో ఒక పర్వత సరస్సుకు చేసిన ప్రయాణం గురించి పొడవైన, వివరమైన కథ రాయండి.", "పై పాఠాన్ని పది వాక్యాలలో మీ మాటల్లో చెప్పండి."),
    "Swahili": ("Andika hadithi ndefu yenye maelezo kuhusu safari ya majira ya baridi kwenda ziwa la milimani.", "Simulia tena maandishi yaliyo hapo juu kwa sentensi kumi."),
    "Turkish": ("Kışın bir dağ gölüne yapılan yolculuk hakkında uzun ve ayrıntılı bir hikâye yaz.", "Yukarıdaki metni on cümleyle yeniden anlat."),
    "Tagalog": ("Sumulat ng mahaba at detalyadong kuwento tungkol sa paglalakbay sa isang lawa sa bundok tuwing taglamig.", "Isalaysay muli ang teksto sa itaas sa sampung pangungusap."),
    "Tamil": ("குளிர்காலத்தில் ஒரு மலை ஏரிக்குச் சென்ற பயணத்தைப் பற்றி நீண்ட, விரிவான கதை எழுதுங்கள்.", "மேலே உள்ள உரையை பத்து வாக்கியங்களில் உங்கள் சொற்களில் கூறுங்கள்."),
}


def texts(target):
    folder = sorted(glob.glob("/Applications/Google Chrome.app/Contents/Frameworks/*.framework/Versions/[0-9]*/Resources"))[-1]

    def messages(code):
        data = Path(folder, f"{code}.lproj/locale.pak").read_bytes()
        count = struct.unpack_from("<H", data, 8)[0]
        index = [struct.unpack_from("<HI", data, 12 + 6 * i) for i in range(count + 1)]
        return {key: re.sub(r"<[^>]+>|\$\d", "", data[at:end].decode("utf8", "ignore")).strip() for (key, at), (_, end) in zip(index, index[1:])}

    own = {name: messages(code) for name, code in LANGUAGES.items()}
    english = own["English"]
    # whole sentences that every language has translated
    keys = [k for k, text in english.items() if len(text) > 40 and "{" not in text and "http" not in text
            and all(k in t and (name == "English" or t[k] != text) for name, t in own.items())]
    Path(target).write_text(json.dumps({name: "\n".join(t[k] for k in keys) for name, t in own.items()}, ensure_ascii=False))


def main(label, source):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from client import MODEL, URL, open_url
    out = csv.writer(sys.stdout)

    def ask(prompt, limit):
        body = {"model": MODEL, "max_tokens": limit, "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}]}
        start = time.time()
        reply = json.load(open_url(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), 900))
        usage, text = reply["usage"], reply["choices"][0]["message"]["content"]
        return usage["prompt_tokens"], usage["completion_tokens"], time.time() - start, hashlib.sha256(text.encode()).hexdigest()[:12]

    def cold(text):  # the time in front keeps the prompt cache out of it
        return ask(f"Run {time.time_ns()}.\n{text}\n\nReply with the single word OK.", 1)

    def row(phase, name, result):
        prompt, tokens, seconds, reply = result
        speed = prompt / seconds if phase == "read" else tokens / seconds
        out.writerow([label, phase, name, prompt, tokens, round(seconds, 3), round(speed, 1), reply])
        sys.stdout.flush()

    own = json.loads(Path(source).read_text())
    chars = {name: 12_000 / cold(text[:12_000])[0] for name, text in own.items()}  # characters a token
    for turn in range(2):
        for name, text in own.items():
            row("read", name, cold(text[turn * (len(text) // 2):][:int(32_000 * chars[name])]))
    for name in own:
        row("write", name, ask(ASK[name][0], 300))
    for name, text in own.items():
        row("reply", name, ask(f"{text[len(text) // 4:][:int(16_000 * chars[name])]}\n\n{ASK[name][1]}", 200))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    texts(sys.argv[2]) if sys.argv[1] == "texts" else main(*sys.argv[1:])
