"""Deterministic romanized-Indic -> native-script transliteration.

No neural models and no network access are involved here.  Romanized Hindi
(Hinglish) is converted with a hand-built lexicon of frequent words plus
spelling rules that turn the token into ITRANS, which
``indic-transliteration`` then maps to the target Indic script.  Other
romanized Indic languages use the rule-based path only, which is best-effort.

The public helper :func:`transliterate_text` leaves protected words alone:
acronyms (``PF``, ``EPFO``), mixed-case proper nouns (``Aadhaar``), English
words, and anything the caller marks as protected (e.g. the indexed corpus
vocabulary).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable, Optional

# Language code returned by lipi-lid -> indic-transliteration target scheme.
# Languages written in Perso-Arabic (Urdu, Sindhi, Kashmiri) are intentionally
# absent: romanized Urdu etc. still get retrieval through the raw query view.
LANGUAGE_TO_SCHEME = {
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "sa": "devanagari",
    "mai": "devanagari",
    "doi": "devanagari",
    "kok": "devanagari",
    "brx": "devanagari",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
    "ml": "malayalam",
    "bn": "bengali",
    "as": "bengali",
    "mni": "bengali",
    "gu": "gujarati",
    "pa": "gurmukhi",
    "or": "oriya",
}

# Trailing virama of each script; a word-final consonant in Hinglish normally
# does not carry a virama ("kab" -> कब, not कब्).
_TRAILING_VIRAMA = re.compile(
    "[\u094d\u09cd\u0a4d\u0a8d\u0acd\u0b4d\u0bbd\u0bbf\u0c4d\u0ccd\u0d4d]$"
)

_ALPHA_RUN = re.compile(r"[A-Za-z]+")

# High-frequency Hinglish words -> ITRANS source spelling.  Using ITRANS as the
# intermediate lets the same lexicon feed every target script.
HINGLISH_LEXICON = {
    # ---- question words ----
    "kya": "kyA", "kyaa": "kyA", "kyun": "kyoM", "kyon": "kyoM", "kyu": "kyoM",
    "kyunki": "kyoMki", "kaise": "kaise", "kaisay": "kaise", "kaisi": "kaisI",
    "kaisa": "kaisA", "kab": "kaba", "kahan": "kahAM", "kaha": "kahAM",
    "kahaan": "kahAM", "kaun": "kauna", "kaunsa": "kaunasA", "kaunsi": "kaunasI",
    "kaunse": "kaunase", "konsa": "kaunasA", "konsi": "kaunasI", "konse": "kaunase",
    "kitna": "kitanA", "kitne": "kitane", "kitni": "kitanI",
    "kis": "kisa", "kise": "kise", "kiska": "kisakA", "kiski": "kisakI", "kiske": "kisake",
    # ---- pronouns / determiners ----
    "main": "maiM", "mai": "maiM", "mein": "meM", "me": "meM",
    "hum": "hama", "humne": "hamane", "humko": "hamako", "humein": "hameM", "hume": "hameM",
    "mujhe": "mujhe", "mujhko": "mujhako", "mera": "merA", "meri": "merI", "mere": "mere",
    "tera": "terA", "teri": "terI", "tere": "tere", "tujhe": "tujhe",
    "tum": "tuma", "tumne": "tumane", "tumko": "tumako",
    "tumhara": "tumhArA", "tumhari": "tumhArI", "tumhare": "tumhAre",
    "aap": "Apa", "aapne": "Apane", "aapko": "Apako", "aapka": "ApakA",
    "aapki": "ApakI", "aapke": "Apake",
    "hamara": "hamArA", "hamari": "hamArI", "hamare": "hamAre",
    "apna": "apanA", "apni": "apanI", "apne": "apane", "khud": "khuda",
    "yeh": "ye", "ye": "ye", "woh": "vo", "wo": "vo",
    "iska": "isakA", "iski": "isakI", "iske": "isake",
    "uska": "usakA", "uski": "usakI", "uske": "usake",
    "inko": "inako", "unko": "unako", "inhe": "inhIM", "unhe": "unhIM",
    "isme": "isameM", "usme": "usameM", "isse": "isase", "usse": "usase",
    "jis": "jisa", "jise": "jise", "jiska": "jisakA", "jiski": "jisakI", "jiske": "jisake",
    "jisme": "jisameM", "jinka": "jinakA", "jinki": "jinakI", "jinke": "jinake",
    "jo": "jo", "sabka": "sabakA", "sabki": "sabakI", "sabke": "sabake",
    # ---- postpositions / particles ----
    "ka": "kA", "ke": "ke", "ki": "kI", "ko": "ko", "se": "se", "par": "para", "pe": "pe",
    "tak": "taka", "liye": "liye", "lie": "liye", "saath": "sAtha", "sath": "sAtha",
    "bina": "binA", "baad": "bAda", "pehle": "pahale", "pahle": "pahale",
    "abhi": "abhI", "ab": "aba", "tab": "taba", "jab": "jaba", "bhi": "bhI", "hi": "hI",
    "sirf": "sirfa", "nahi": "nahIM", "nahin": "nahIM", "na": "nA",
    "haan": "hAM", "han": "hAM", "ha": "hAM", "ji": "jI", "aur": "aura", "ya": "yA",
    "toh": "to", "to": "to", "koi": "koI", "kuch": "kuCa", "kuchh": "kuCa",
    "sab": "saba", "sabhi": "sabhI", "sabse": "sabase", "har": "hara",
    "ek": "eka", "do": "do", "teen": "tIna", "char": "cAra", "paanch": "pAMca",
    "panch": "pAMca", "chhe": "che", "saat": "sAta", "aath": "ATha", "nau": "nau",
    "das": "dasa", "sau": "sau", "hazaar": "hajAra", "hazar": "hajAra",
    "lakh": "lAkha", "crore": "karoDa", "karod": "karoDa",
    "wala": "vAlA", "wali": "vAlI", "wale": "vAle", "walo": "vAlo",
    "warna": "varnA", "wajah": "vajaha", "vajah": "vajaha", "waqt": "vakta", "wakt": "vakta",
    # ---- verbs ----
    "hai": "hai", "hain": "haiM", "hoon": "hUM", "hun": "hUM", "hu": "hU",
    "tha": "thA", "thi": "thI", "the": "the", "ho": "ho", "hona": "honA",
    "hoga": "hogA", "hogi": "hogI", "honge": "hoge", "hua": "huA", "hui": "huI", "hue": "hue",
    "hota": "hotA", "hoti": "hotI", "hote": "hote",
    "raha": "rahA", "rahi": "rahI", "rahe": "rahe", "rahta": "rahatA", "rahti": "rahatI",
    "rahte": "rahate", "rehta": "rahatA", "rehti": "rahatI", "rehte": "rahate",
    "rahna": "rahanA", "rehna": "rahanA", "raho": "raho", "rahega": "rahegA",
    "rahegi": "rahegI", "rahenge": "raheMge", "rahunga": "rahUMgA", "rahungi": "rahUMgI",
    "karna": "karanA", "krna": "karanA", "karo": "karo", "kro": "karo", "kare": "kare",
    "karein": "kareM", "karen": "kareM", "kren": "kareM", "karne": "karane", "kar": "kara",
    "karta": "karatA", "karti": "karatI", "karte": "karate", "karega": "karegA",
    "karegi": "karegI", "karenge": "kareMge", "kiya": "kiyA", "kiye": "kiye",
    "karu": "karU", "karun": "karUM", "karunga": "karUMgA", "karungi": "karUMgI",
    "karwana": "karavAnA", "karwao": "karavAo", "karwane": "karavAne", "karwa": "karavA",
    "chahiye": "cAhie", "chahie": "cAhie", "chaiye": "cAhie", "chahye": "cAhie", "chahiya": "cAhie",
    "sakta": "sakatA", "sakte": "sakate", "sakti": "sakatI", "saka": "sakA", "sake": "sake",
    "sakunga": "sakUMgA", "sakoge": "sakoge",
    "milta": "milatA", "milti": "milatI", "milte": "milate", "milega": "milegA",
    "milegi": "milegI", "milenge": "mileMge", "mila": "milA", "mili": "milI", "mile": "mile",
    "milna": "milanA", "mil": "mila", "milo": "milo", "milunga": "milUMgA",
    "deta": "detA", "deti": "detI", "dete": "dete", "dena": "denA", "dega": "degA",
    "degi": "degI", "denge": "deMge", "diya": "diyA", "diye": "diye", "di": "dI",
    "de": "de", "dijiye": "dIjie", "deni": "denI",
    "leta": "letA", "leti": "letI", "lete": "lete", "lena": "lenA", "lega": "legA",
    "legi": "legI", "lenge": "leMge", "liya": "liyA", "liye": "liye", "li": "lI",
    "le": "le", "lo": "lo", "lijiye": "lIjie", "lene": "lene",
    "jata": "jAtA", "jati": "jAtI", "jate": "jAte", "jana": "janA", "jao": "jAo",
    "jaye": "jAe", "jayein": "jAeM", "jayega": "jAegA", "jayegi": "jAegI",
    "jayenge": "jAeMge", "jaega": "jAegA", "jaegi": "jAegI", "jaenge": "jAeMge",
    "gaya": "gayA", "gayi": "gayI", "gaye": "gaye", "ja": "jA", "jane": "jAne",
    "jaunga": "jAU.ngA", "jaoge": "jAoge", "jaane": "jAne", "jaana": "jAnA", "jaan": "jAna",
    "aata": "AtA", "aati": "AtI", "aate": "Ate", "aana": "AnA", "aao": "Ao",
    "aaye": "Ae", "aaya": "AyA", "aayi": "AyI", "aayega": "AegA", "aayegi": "AegI",
    "aayenge": "AeMge", "aa": "A", "aaunga": "AU.ngA", "aane": "Ane", "aake": "Ake",
    "aakar": "Akar", "ana": "AnA",
    "batao": "batAo", "batana": "batAnA", "bata": "batA", "bataiye": "batAiye",
    "bataen": "batAeM", "bataein": "batAeM", "bataunga": "batAU.ngA", "bataye": "batAye",
    "bataon": "batAoM", "btao": "batAo",
    "samjhao": "samajhAo", "samajhao": "samajhAo", "samjha": "samajhA", "samjho": "samajho",
    "samajhna": "samajhanA", "samajh": "samajha", "samjhe": "samajhe", "samjhi": "samajhI",
    "samjhaunga": "samajhAU.ngA", "samajhna": "samajhanA",
    "dikhana": "dikhAnA", "dikhao": "dikhAo", "dikhta": "dikhatA", "dikhti": "dikhatI",
    "dikhte": "dikhate", "dikhega": "dikhegA", "dikhegi": "dikhegI", "dikha": "dikhA",
    "dikhai": "dikhAI", "dikhaye": "dikhAye", "dikhayein": "dikhAeM", "dikh": "dikha",
    "nikalna": "nikalanA", "nikal": "nikala", "nikala": "nikalA", "nikali": "nikalI",
    "nikalti": "nikalatI", "niklega": "nikalegA", "niklegi": "nikalegI", "nikle": "nikale",
    "nikalo": "nikalo", "nikalne": "nikalane", "nikalkar": "nikalakara",
    "bharna": "bharanA", "bhara": "bharA", "bharti": "bharatI", "bhare": "bhare",
    "bharega": "bharegA", "bharegi": "bharegI", "bhar": "bhara", "bharo": "bharo",
    "bharne": "bharane", "bharwana": "bharavAnA",
    "jama": "jamA", "jamaa": "jamA", "jamao": "jamAo", "jamane": "jamAne",
    "khatam": "khatama", "khatm": "khatama", "band": "baMda", "bandh": "baMdha",
    "khul": "khula", "khula": "khulA", "khulti": "khulatI", "khulega": "khulegA",
    "khulegi": "khulegI", "khulna": "khulanA", "kholna": "kholanA", "kholo": "kholo",
    "khola": "kholA", "kholi": "kholI", "khole": "khole", "khol": "khola",
    "chalu": "cAlU", "shuru": "shurU", "suru": "shurU", "shuruaat": "shurUAta",
    "shuruwat": "shurUAta", "suruaat": "shurUAta",
    "lagta": "lagatA", "lagti": "lagatI", "lagte": "lagate", "lagega": "lagegA",
    "lagegi": "lagegI", "lagenge": "lageMge", "laga": "lagA", "lagi": "lagI",
    "lage": "lage", "lag": "laga", "lagne": "lagane", "lagao": "lagAo", "lagana": "lagAnA",
    "banta": "banatA", "banti": "banatI", "bante": "banate", "banega": "banegA",
    "banegi": "banegI", "banenge": "baneMge", "bana": "banA", "bani": "banI", "bane": "bane",
    "banna": "bananA", "banao": "banAo", "banane": "banAne", "banwana": "banavAnA",
    "banwaye": "banavAye", "banwaya": "banavAyA", "banwao": "banavAo", "banwane": "banavAne",
    "banaye": "banAye", "banayein": "banAeM", "banai": "banAI", "banta": "banatA",
    "padna": "paDhanA", "padho": "paDho", "padha": "paDhA", "padhi": "paDhI",
    "padhe": "paDhe", "padhai": "paDhAI", "padhta": "paDhatA", "padhti": "paDhatI",
    "padhte": "paDhate", "padhna": "paDhanA", "padho": "paDho",
    "likhna": "likhanA", "likho": "likho", "likha": "likhA", "likhi": "likhI",
    "likhe": "likhe", "likhwao": "likhavAo", "likhwana": "likhavAnA",
    "khana": "khAnA", "khao": "khAo", "khaya": "khAyA", "khai": "khAI", "khaye": "khAe",
    "pina": "pInA", "piyo": "piyo", "piya": "piyA", "pii": "pI", "pi": "pI", "pine": "pIne",
    "sona": "sonA", "so": "so", "soya": "soyA", "soi": "soI", "soye": "soe", "sone": "sone",
    "uthna": "uThanA", "utho": "uTho", "utha": "uThA", "uthi": "uThI", "uthe": "uThe",
    "baithna": "baiThanA", "baitho": "baiTho", "baitha": "baiThA", "baithi": "baiThI",
    "baithe": "baiThe",
    "chalna": "calanA", "chalo": "calo", "chala": "calA", "chali": "calI", "chale": "cale",
    "chal": "cala", "chalne": "calane", "chalega": "calegA", "chalegi": "calegI",
    "chalenge": "caleMge", "chalao": "calAo", "chalana": "calAnA",
    "rukna": "rukanA", "ruko": "ruko", "ruka": "rukA", "ruki": "rukI", "ruke": "ruke",
    "rukne": "rukane", "rukega": "rukegA", "rukegi": "rukegI",
    "dekhna": "dekhanA", "dekho": "dekho", "dekha": "dekhA", "dekhi": "dekhI",
    "dekhe": "dekhe", "dekhega": "dekhegA", "dekhegi": "dekhegI", "dekh": "dekha",
    "dekhne": "dekhane",
    "sunna": "sunanA", "suno": "suno", "suna": "sunA", "suni": "sunI", "sune": "sune",
    "sunne": "sunane", "sunega": "sunegA", "sunegi": "sunegI",
    "bolna": "bolanA", "bolo": "bolo", "bola": "bolA", "boli": "bolI", "bole": "bole",
    "bolne": "bolane", "bolega": "bolegA", "bolegi": "bolegI",
    "maangna": "mAMganA", "maango": "mAMgo", "maanga": "mAMgA", "maangi": "mAMgI",
    "maange": "mAMge", "maang": "mAMga", "mangna": "mAMganA", "mango": "mAMgo",
    "manga": "mAMgA", "mangi": "mAMgI", "mange": "mAMge", "mang": "mAMga",
    "bhejna": "bhejanA", "bhejo": "bhejo", "bheja": "bhejA", "bheji": "bhejI",
    "bheje": "bheje", "bhej": "bheja", "bhejne": "bhejane", "bhejwao": "bhejavAo",
    "bhejwana": "bhejavAnA",
    "bhool": "bhUla", "bhul": "bhUla", "bhoolna": "bhUlanA", "bhulna": "bhUlanA",
    "bhoolo": "bhUlo", "bhulo": "bhUlo", "bhoola": "bhUlA", "bhula": "bhUlA",
    "bhooli": "bhUlI", "bhuli": "bhUlI", "yaad": "yAda", "yad": "yAda",
    "sochna": "socanA", "socho": "soco", "socha": "socA", "sochi": "socI", "soche": "soce",
    "pehchan": "pahacAna", "pehchaan": "pahacAna", "pahchan": "pahacAna",
    "pehchano": "pahacAno", "pehchane": "pahacAne",
    "janna": "jAnanA", "jaano": "jAno", "janta": "jAnatA", "jante": "jAnate",
    "janti": "jAnatI", "janana": "jAnanA",
    "chhutti": "CuTTI", "chutti": "CuTTI", "chhuttiyan": "CuTTiyAM",
    # ---- nouns ----
    "paisa": "paisA", "paise": "paise", "rupaya": "rupayA", "rupaye": "rupaye",
    "rupay": "rupaye", "rupee": "rupI", "rupaiya": "rupaiyA",
    "kaam": "kAma", "kam": "kama", "naukri": "naukarI", "naukari": "naukarI", "nokri": "naukarI",
    "ghar": "ghara", "gaon": "gAMva", "gav": "gAMva", "gam": "gAMva",
    "sheher": "shahara", "shahar": "shahara", "sahar": "shahara", "desh": "desha",
    "bharat": "bhArata", "aadhaar": "AdhAra", "aadhar": "AdhAra", "adhar": "AdhAra",
    "adhaar": "AdhAra", "khata": "khAtA", "khaata": "khAtA", "khato": "khAtoM",
    "dhan": "dhana", "rashi": "rAshi", "rakam": "rakama", "raqam": "rakama",
    "samay": "samaya", "der": "dera", "din": "dina", "dino": "dinoM",
    "mahina": "mahInA", "mahine": "mahIne", "mhine": "mahIne", "mahino": "mahInoM",
    "saal": "sAla", "sal": "sAla", "saalon": "sAloM", "varsh": "varSha",
    "tarikh": "tArIkha", "tareekh": "tArIkha", "tariq": "tArIkha",
    "dastavez": "dastAveza", "dastavej": "dastAveza", "dastaveza": "dastAveza",
    "kagaz": "kAgaza", "kagzat": "kAgazAta",
    "jankari": "jAnakArI", "jaankari": "jAnakArI", "jankaree": "jAnakArI",
    "suchna": "sUcanA", "soochna": "sUcanA", "samasya": "samasyA",
    "pareshani": "pareshAnI", "dikkat": "dikkata", "madad": "madada",
    "sahayata": "sahAyatA", "sahayta": "sahAyatA", "suvidha": "suvidhA",
    "labh": "lAbha", "fayda": "fAyadA", "faida": "fAyadA", "niyam": "niyama",
    "niyum": "niyama", "kanun": "kAnUna", "kanoon": "kAnUna", "adhikar": "adhikAra",
    "yojana": "yojanA", "yojna": "yojanA", "sarkar": "sarakAra", "sarkari": "sarakArI",
    "dafatar": "dafatara", "daftar": "dafatara", "karyalaya": "kAryAlaya",
    "vyakti": "vyakti", "aadmi": "AdamI", "admi": "AdamI", "log": "loga", "logon": "logoM",
    "bhai": "bhAI", "behen": "bahana", "behan": "bahana", "maa": "mAM", "ma": "mAM",
    "pita": "pitA", "beta": "beTA", "beti": "beTI", "baccha": "baccA", "bacche": "bacce",
    "bacchi": "baccI", "karan": "kAraNa", "sanket": "saMketa", "panchayat": "paMcAyata",
    "nagar": "nagara", "rajya": "rAjya", "jila": "jilA", "zila": "jilA",
    "vidyalaya": "vidyAlaya", "shiksha": "shikSA", "pariksha": "parIkSA",
    "dawai": "davAI", "dawa": "davA", "ilaj": "ilAja", "bijli": "bijalI",
    "pani": "pAnI", "paani": "pAnI", "kapda": "kapadA", "makaan": "makAna",
    "makan": "makAna", "kiraya": "kirAyA", "zameen": "jamIna", "jameen": "jamIna",
    "jamin": "jamIna", "sampatti": "saMpatti", "kitab": "kitAba", "kitabein": "kitAbeM",
    "kitaben": "kitAbeM", "kitabon": "kitAboM", "lipi": "bhASA", "bhaasha": "bhASA",
    "hindi": "hindI", "angrezi": "aMgrejI",
    "kista": "kista", "kisht": "kista", "kisan": "kisAna", "kisanon": "kisAnoM",
    "kheti": "khetI", "fasal": "fasala", "bima": "bImA", "vetan": "vetana",
    "bhatta": "bhattA", "aavedan": "Avedana", "shulk": "shulka", "kharcha": "kharca",
    "kharch": "kharca", "kamai": "kamAI", "bachat": "bacata", "udhar": "udhAra",
    "byaj": "byAja", "byaaj": "byAja", "praman": "pramANa", "pramaan": "pramANa",
    "saboot": "sabUta", "nakal": "nakala", "hastakshar": "hastAkShara",
    "angutha": "aMgUThA", "tasveer": "tasvIra", "naam": "nAma", "nam": "nAma",
    "pata": "patA", "aaj": "Aja", "aj": "Aja", "kal": "kala", "parson": "parasoM",
    "yahan": "yahAM", "wahan": "vahAM", "idhar": "idhara", "udhar": "udhara",
    "jahan": "jahAM", "yahin": "yahIM", "wahin": "vahIM",
    "subah": "subaha", "shaam": "shAma", "raat": "rAta", "matlab": "matalaba",
    "matlb": "matalaba", "bhaiya": "bhaiyA", "didi": "dIdI",
    "badalne": "badalane", "badalna": "badalanA", "badla": "badalA", "badli": "badalI",
    "badle": "badale", "badlo": "badalo", "badal": "badala",
    "jodne": "joDane", "jodna": "joDanA", "joda": "joDA", "jodi": "joDI", "jode": "joDe",
    "jodo": "joDo", "jodein": "joDeM", "jod": "joDa", "judne": "juDane", "judna": "juDanA",
    # ---- connectors / quantifiers / adjectives ----
    "isliye": "isaliye", "isliy": "isaliye", "lekin": "lekina", "magar": "magara",
    "phir": "phira", "fir": "phira", "fhir": "phira", "agar": "agara", "balki": "balki",
    "keval": "kevala", "bas": "basa", "bass": "basa", "thoda": "thoDA", "thodi": "thoDI",
    "thode": "thoDe", "thora": "thoDA", "bahut": "bahuta", "bhot": "bahuta",
    "bhut": "bahuta", "zyada": "jyAdA", "jyada": "jyAdA", "jada": "jyAdA",
    "ziyada": "jyAdA", "zyaada": "jyAdA", "accha": "acChA", "acha": "acChA",
    "achha": "acChA", "achhe": "acChe", "theek": "ThIka", "thik": "ThIka",
    "sahi": "sahI", "galat": "galata", "galath": "galata", "naya": "nayA",
    "nayi": "nayI", "naye": "naye", "purana": "purAnA", "purani": "purAnI",
    "purane": "purAne", "bada": "baDA", "badi": "baDI", "bade": "baDe",
    "chhota": "CotA", "chota": "CotA", "chhoti": "CotI", "choti": "CotI",
    "chhote": "CoTe", "chote": "CoTe", "pehla": "pahalA", "pahla": "pahalA",
    "pehli": "pahalI", "pahli": "pahalI", "aakhri": "AkhirI", "akhri": "AkhirI",
    "bilkul": "bilakula", "bilakul": "bilakula", "zaroori": "jarUrI", "jaruri": "jarUrI",
    "zaruri": "jarUrI", "jaroori": "jarUrI", "zarurat": "jarUrata", "jarurat": "jarUrata",
    "jaroorat": "jarUrata", "zaroor": "jarUra", "jarur": "jarUra", "mumkin": "mumakina",
    "aasan": "AsAna", "asan": "AsAna", "asani": "AsAnI", "mushkil": "mushkila",
    "seedha": "sIdhA", "sidha": "sIdhA", "seedhe": "sIdhe", "sidhe": "sIdhe",
    "seedhi": "sIdhI", "jaldi": "jaldI", "jald": "jalda", "turant": "turanta",
    "alag": "alaga", "saare": "sAre", "sare": "sAre", "saara": "sArA", "sara": "sArA",
    "saari": "sArI", "sari": "sArI", "poora": "pUrA", "pura": "pUrA", "poori": "pUrI",
    "puri": "pUrI", "poore": "pUre", "pure": "pUre", "aadha": "AdhA", "aadhi": "AdhI",
    "adha": "AdhA", "adhi": "AdhI", "kripya": "kRpayA", "dhanyavaad": "dhanyavAda",
    "dhanyawad": "dhanyavAda", "shukriya": "shukriyA", "namaste": "namaste",
    "namaskar": "namaskAra",
}

# Common English words that must never be transliterated, even if lipi-lid
# labels a span containing them as romanized Hindi.
ENGLISH_GUARD = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its
    itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    please tell give show find get got make take need want know help work works working apply
    online status check update process steps step documents document required requirement
    requirements eligibility eligible last date time money amount account card form rules rule
    scheme details detail information info claim withdraw withdrawal balance transfer payment
    loan pension insurance tax salary job government portal website link otp aadhaar aadhar pan
    epfo pf uan kyc bank passbook ifsc mobile number email address proof list new old first
    second third month months year years day days also only all any some less much many very
    here this that these those main many max min available available download upload submit
    verify verified verification valid validity how when where which who why can could should
    would will shall may might must have has had
    """.split()
)

# Alias kept for readability at call sites.
_HINGLISH_LEXICON = HINGLISH_LEXICON
_ENGLISH_GUARD = ENGLISH_GUARD


@lru_cache(maxsize=1)
def _sanscript():
    from indic_transliteration import sanscript  # imported lazily for fast startup

    return sanscript


def _scheme_name(language: str) -> Optional[str]:
    scheme = LANGUAGE_TO_SCHEME.get(language)
    if scheme is None:
        return None
    return getattr(_sanscript(), scheme.upper())


def supported_transliteration_languages():
    """Language codes for which romanized -> native transliteration is wired up."""
    return tuple(sorted(LANGUAGE_TO_SCHEME))


@lru_cache(maxsize=8192)
def _convert_word(lower: str, language: str, use_lexicon: bool) -> str:
    """Convert one lowercase ASCII word to the native script of ``language``."""
    target = _scheme_name(language)
    if target is None:
        return lower
    source = HINGLISH_LEXICON.get(lower) if use_lexicon else None
    if source is None:
        source = roman_to_itrans(lower)
    if not source:
        return lower
    try:
        out = _sanscript().transliterate(source, _sanscript().ITRANS, target)
    except Exception:
        return lower
    out = _TRAILING_VIRAMA.sub("", out).strip()
    return out or lower


def roman_to_itrans(word: str) -> str:
    """Turn a Hinglish spelling into an ITRANS source string.

    This is deliberately rule-based: doubled vowels are lengthened, common
    English-influenced spellings are remapped, and a word-final short ``a``,
    ``i`` or ``u`` (which Hinglish writes long: mera, nahi, karu) is
    lengthened.  Consonant digraphs such as ``kh``, ``gh``, ``ch``, ``sh`` and
    ``th`` are already ITRANS digraphs, so they need no special handling.
    """
    w = word.lower()
    if not w:
        return w
    w = w.replace("aaung", "AU.ng")  # aaunga -> आऊंगा (ITRANS "AUM" would mean ॐ)
    w = w.replace("aung", "AU.ng")  # jaunga -> जाऊंगा
    w = w.replace("chh", "C")  # छ
    w = w.replace("aa", "A")
    w = w.replace("ee", "I")
    w = w.replace("oo", "U")
    w = w.replace("ou", "au")
    w = w.replace("w", "v")
    w = w.replace("z", "j")
    w = w.replace("f", "ph")
    w = w.replace("q", "k")
    w = w.replace("x", "ks")
    if len(w) >= 4 and w.endswith("ein"):
        w = w[:-3] + "eM"
    elif len(w) >= 4 and w.endswith("ain"):
        w = w[:-3] + "aiM"
    elif len(w) >= 2 and w.endswith("a") and w[-2] not in "aeiou":
        w = w[:-1] + "A"
    elif len(w) >= 2 and w.endswith("i") and w[-2] not in "aeiou":
        w = w[:-1] + "I"
    elif len(w) >= 2 and w.endswith("u") and w[-2] not in "aeiou":
        w = w[:-1] + "U"
    return w


def _should_protect(
    word: str,
    protect: frozenset,
    at_sentence_start: bool,
) -> bool:
    """Decide whether a word must stay exactly as written."""
    if len(word) <= 1:
        return True
    lower = word.lower()
    # Mixed-case proper nouns / acronyms (Aadhaar, EPFO, PF) stay untouched.
    if any(ch.isupper() for ch in word[1:]):
        return True
    if word[0].isupper() and not at_sentence_start:
        return True
    if lower in ENGLISH_GUARD:
        return True
    if lower in protect:
        return True
    return False


def transliterate_text(
    text: str,
    language: str,
    protect_words: Optional[Iterable[str]] = None,
    *,
    at_sentence_start: bool = False,
    lexicon_only: bool = False,
) -> str:
    """Transliterate romanized ``text`` into the script of ``language``.

    Parameters
    ----------
    text:
        Usually one lipi-lid segment (or a whole short query).
    language:
        lipi-lid language code that decides the target script (e.g. ``"hi"``
        -> Devanagari, ``"ta"`` -> Tamil).  Unsupported languages return the
        text unchanged.
    protect_words:
        Lowercase words that must stay in Latin (typically corpus vocabulary).
    at_sentence_start:
        Whether ``text`` starts a sentence; sentence-initial capitalised words
        are still transliterated when they look Indic (Mera -> मेरा).
    lexicon_only:
        Only transliterate words present in :data:`HINGLISH_LEXICON`.  This is
        used for lipi-lid's "uncertain" spans, where rule-based conversion
        could mangle English words.
    """
    if not text or _scheme_name(language) is None:
        return text
    protect = frozenset(w.lower() for w in protect_words) if protect_words else frozenset()
    use_lexicon = language == "hi"
    if language not in LANGUAGE_TO_SCHEME:
        return text

    out = []
    cursor = 0

    def _at_sentence_start(txt: str, pos: int, base_start: bool) -> bool:
        if base_start and pos == 0:
            return True
        j = pos - 1
        while j >= 0 and txt[j].isspace():
            j -= 1
        if j < 0:
            return base_start
        return txt[j] in ".!?।॥:;\u0964"

    for match in _ALPHA_RUN.finditer(text):
        word = match.group(0)
        out.append(text[cursor:match.start()])
        cursor = match.end()
        start_flag = _at_sentence_start(text, match.start(), at_sentence_start)
        lower = word.lower()

        # A lexicon word is a strong signal of the target language and wins
        # over the English guard ("main" -> मैं, "to" -> तो, "Aadhaar" ->
        # आधार).  Explicitly protected words (corpus vocabulary) and
        # mixed-case/acronym tokens always stay as written.
        if use_lexicon and lower in HINGLISH_LEXICON:
            mixed_case = any(ch.isupper() for ch in word[1:])
            if mixed_case or lower in protect:
                out.append(word)
            else:
                converted = _convert_word(lower, language, True)
                out.append(converted if converted != lower else word)
            continue

        if lexicon_only or _should_protect(word, protect, start_flag):
            out.append(word)
            continue

        if not word.isalpha():
            out.append(word)
            continue

        converted = _convert_word(lower, language, use_lexicon)
        out.append(converted if converted else word)

    out.append(text[cursor:])
    return "".join(out)


def transliterate_word(
    word: str,
    language: str,
    protect_words: Optional[Iterable[str]] = None,
) -> str:
    """Transliterate a single word (convenience helper)."""
    return transliterate_text(word, language, protect_words)


def is_native_script_word(word: str) -> bool:
    """True when ``word`` contains a letter outside basic Latin ASCII."""
    return any(ch.isalpha() and ord(ch) > 127 for ch in word)


def normalize_unicode(text: str) -> str:
    """NFC-normalise and normalise line endings / surrounding whitespace."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()
