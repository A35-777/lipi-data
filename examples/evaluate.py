"""Evaluate retrieval, citations and extractive answers on the bundled corpus.

Runs entirely offline against the local model cache.  Usage::

    python examples/evaluate.py

Compares three configurations on the same corpus (default chunking 500/100
and title-prefixed passages for all of them):
  * raw only            - dense retrieval on the raw query, no lexical signal
  * raw + translit      - dense retrieval fused over raw + transliterated views
  * hybrid (default)    - raw + translit + enhanced lexical signal (weight 0.10)

The default configuration additionally reports citation, answer, highlight,
table and correction metrics, plus answer-content checks for the savings /
PDF / corrigendum queries.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "src"))

from lipi_data import QueryAnalyzer, Retriever  # noqa: E402

# (category, query, expected document id)
QUERIES = [
    # ---------------- English ----------------
    ("english", "How can I withdraw my PF money after leaving my job?", "epfo-pf-withdrawal.md"),
    ("english", "What documents are needed for a fresh passport?", "passport.md"),
    ("english", "When will I receive my income tax refund?", "income-tax-refund.md"),
    ("english", "How do I transfer my PF when changing jobs?", "pf-transfer.md"),
    ("english", "What is the health cover amount under Ayushman Bharat?", "ayushman-bharat.md"),
    ("english", "What is the fee for updating the address on Aadhaar online?", "aadhaar-update.md"),
    # savings schemes, PDF tables and the corrigendum
    ("english", "What is the interest rate on a 5-Year Time Deposit?", "savings-schemes-corrigendum.md"),
    ("english", "What is the corrected interest rate for the 1-Year Time Deposit?", "savings-schemes-corrigendum.md"),
    ("english", "What is the minimum deposit for a Sukanya Samriddhi Yojana account?", "post-office-savings-schemes.pdf"),
    ("english", "What is the maturity period of Kisan Vikas Patra?", "post-office-savings-schemes.pdf"),
    ("english", "What is the interest rate of the Post Office Monthly Income Scheme?", "post-office-savings-schemes.pdf"),
    ("english", "What is the interest rate on the 15-Year Public Provident Fund?", "post-office-savings-schemes.pdf"),
    ("english", "When can a Sukanya Samriddhi account be closed prematurely?", "post-office-savings-schemes.pdf"),
    ("english", "What documents are needed to open a post office time deposit account?", "savings-schemes.md"),
    ("english", "Premature closure of National Savings Certificate", "savings-schemes.md"),
    ("english", "What is the tax benefit on National Savings Certificate?", "savings-schemes.md"),
    # ---------------- Hinglish / code-mixed ----------------
    ("hinglish", "PF ka paisa kab milega?", "epfo-pf-withdrawal.md"),
    ("hinglish", "EPFO se PF withdrawal kaise kare, document kya chahiye?", "epfo-pf-withdrawal.md"),
    ("hinglish", "mera Aadhaar card update kaise kare", "aadhaar-update.md"),
    ("hinglish", "PM Kisan ka paisa kitne din mein aata hai", "pm-kisan.md"),
    ("hinglish", "passport banane ke liye kya document chahiye", "passport.md"),
    ("hinglish", "Ayushman card kaise banwaye", "ayushman-bharat.md"),
    ("hinglish", "ration card mein naam kaise jode", "ration-card.md"),
    ("hinglish", "ITR refund status kaise check kare", "income-tax-refund.md"),
    ("hinglish", "naukri badalne par PF transfer kaise kare", "pf-transfer.md"),
    ("hinglish", "MGNREGA job card kaise banaye", "mgnrega-job-card.md"),
    ("hinglish", "Aadhaar card mein mobile number kaise update kare", "aadhaar-update.md"),
    ("hinglish", "PM Awas Yojana ka paisa kab milta hai", "pmay-housing.md"),
    ("hinglish", "Jan Dhan account kaise khole", "jan-dhan-account.md"),
    ("hinglish", "UAN activate kaise kare aur passbook kaise dekhe", "epf-uan-passbook.md"),
    ("hinglish", "PAN card kaise apply kare", "pan-card.md"),
    ("hinglish", "passport police verification mein kitna time lagta hai", "passport.md"),
    ("hinglish", "mujhe apna PF withdrawal status check karna hai", "epfo-pf-withdrawal.md"),
    ("hinglish", "Ayushman card se kitna ilaj free milta hai", "ayushman-bharat.md"),
    ("hinglish", "MGNREGA mein kitne din ka kaam milta hai", "mgnrega-job-card.md"),
    ("hinglish", "Jan Dhan account mein kitna balance rakhna padta hai", "jan-dhan-account.md"),
    # savings schemes, PDF tables and the corrigendum
    ("hinglish", "1 saal ki time deposit par kitna interest rate milta hai?", "savings-schemes-corrigendum.md"),
    ("hinglish", "5 saal ki time deposit par kitna interest milta hai?", "savings-schemes-corrigendum.md"),
    ("hinglish", "post office savings account ka interest rate kitna hai?", "savings-schemes-corrigendum.md"),
    ("hinglish", "Sukanya Samriddhi Yojana interest rate kya hai?", "post-office-savings-schemes.pdf"),
    ("hinglish", "Kisan Vikas Patra kitne saal mein double hota hai?", "post-office-savings-schemes.pdf"),
    ("hinglish", "Kisan Vikas Patra kitne mahine mein double hota hai?", "post-office-savings-schemes.pdf"),
    ("hinglish", "PPF ka interest rate kya hai?", "post-office-savings-schemes.pdf"),
    ("hinglish", "Post Office Monthly Income Scheme interest rate", "post-office-savings-schemes.pdf"),
    ("hinglish", "Sukanya Samriddhi account kab close kar sakte hain?", "post-office-savings-schemes.pdf"),
    ("hinglish", "post office time deposit account kaise khole", "savings-schemes.md"),
    # ---------------- Hindi (Devanagari) ----------------
    ("hindi", "मेरा पीएफ का पैसा कब मिलेगा?", "epfo-pf-withdrawal.md"),
    ("hindi", "आधार कार्ड में मोबाइल नंबर कैसे बदलें?", "aadhaar-update.md"),
    ("hindi", "आयकर रिफंड कब आएगा?", "income-tax-refund.md"),
    ("hindi", "नौकरी बदलने पर पीएफ ट्रांसफर कैसे करें?", "pf-transfer.md"),
    ("hindi", "पासपोर्ट के लिए पुलिस वेरिफिकेशन में कितना समय लगता है?", "passport.md"),
    ("hindi", "पीएम किसान का पैसा कितने दिन में आता है?", "pm-kisan.md"),
    ("hindi", "राशन कार्ड में नाम कैसे जोड़ें?", "ration-card.md"),
    ("hindi", "आयुष्मान कार्ड कैसे बनवाएं?", "ayushman-bharat.md"),
    ("hindi", "जन धन खाता कैसे खोलें?", "jan-dhan-account.md"),
    ("hindi", "पैन कार्ड कैसे अप्लाई करें?", "pan-card.md"),
    ("hindi", "यूएएन पासबुक कैसे देखें?", "epf-uan-passbook.md"),
    ("hindi", "पीएम आवास योजना में किस्त कब मिलती है?", "pmay-housing.md"),
    # savings schemes, PDF tables and the corrigendum
    ("hindi", "एक साल की टाइम डिपॉजिट पर कितना ब्याज मिलता है?", "savings-schemes-corrigendum.md"),
    ("hindi", "सुकन्या समृद्धि योजना की ब्याज दर क्या है?", "post-office-savings-schemes.pdf"),
    ("hindi", "किसान विकास पत्र कितने समय में दोगुना होता है?", "post-office-savings-schemes.pdf"),
    ("hindi", "पीपीएफ की ब्याज दर क्या है?", "post-office-savings-schemes.pdf"),
    ("hindi", "पोस्ट ऑफिस टाइम डिपॉजिट खाता कैसे खोलें?", "post-office-savings-schemes.pdf"),
    ("hindi", "सुकन्या समृद्धि खाता कब बंद किया जा सकता है?", "post-office-savings-schemes.pdf"),
    # ---------------- Other Indian languages (native script) ----------------
    ("indic_native", "माझं पीएफ पैसे कधी मिळतील?", "epfo-pf-withdrawal.md"),
    ("indic_native", "आधार कार्डमध्ये मोबाइल नंबर कसा बदलायचा?", "aadhaar-update.md"),
    ("indic_native", "পোস্ট অফিস টাইম ডিপোজিটে কত সুদ পাওয়া যায়?", "savings-schemes-corrigendum.md"),
    ("indic_native", "আমার পিএফ টাকা কবে পাব?", "epfo-pf-withdrawal.md"),
    ("indic_native", "আধার কার্ডে মোবাইল নম্বর কীভাবে বদলাব?", "aadhaar-update.md"),
    ("indic_native", "পাসপোর্টের জন্য কী কী নথি লাগে?", "passport.md"),
    ("indic_native", "সুকন্যা সমৃদ্ধি যোজনার সুদের হার কত?", "post-office-savings-schemes.pdf"),
    ("indic_native", "কিসান বিকাশ পত্র কত মাসে দ্বিগুণ হয়?", "post-office-savings-schemes.pdf"),
    ("indic_native", "நான் என் PF பணத்தை எப்போது பெறுவேன்?", "epfo-pf-withdrawal.md"),
    ("indic_native", "ஆதார் அட்டையில் மொபைல் எண்ணை எப்படி மாற்றுவது?", "aadhaar-update.md"),
    ("indic_native", "பாஸ்போர்ட்டுக்கு என்ன ஆவணங்கள் தேவை?", "passport.md"),
    ("indic_native", "சுகன்யா சம்ரித்தி திட்டத்தின் வட்டி விகிதம் என்ன?", "post-office-savings-schemes.pdf"),
    ("indic_native", "சுகன்யா சம்ரித்தி கணக்கை எப்போது முன்கூட்டியே மூடலாம்?", "post-office-savings-schemes.pdf"),
    ("indic_native", "నా పీఎఫ్ డబ్బు ఎప్పుడు వస్తుంది?", "epfo-pf-withdrawal.md"),
    ("indic_native", "ఆధార్ కార్డులో మొబైల్ నంబర్ ఎలా మార్చాలి?", "aadhaar-update.md"),
    ("indic_native", "పాస్‌పోర్ట్ కోసం ఏ పత్రాలు కావాలి?", "passport.md"),
    ("indic_native", "సుకన్య సమృద్ధి యోజన వడ్డీ రేటు ఎంత?", "post-office-savings-schemes.pdf"),
    ("indic_native", "కిసాన్ వికాస్ పత్ర ఎన్ని నెలల్లో రెట్టింపు అవుతుంది?", "post-office-savings-schemes.pdf"),
    ("indic_native", "ನನ್ನ PF ಹಣವನ್ನು ಯಾವಾಗ ಪಡೆಯಬಹುದು?", "epfo-pf-withdrawal.md"),
    ("indic_native", "ಆಧಾರ್ ಕಾರ್ಡ್‌ನಲ್ಲಿ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಹೇಗೆ ಬದಲಿಸುವುದು?", "aadhaar-update.md"),
    ("indic_native", "ಸುಕನ್ಯಾ ಸಮೃದ್ಧಿ ಯೋಜನೆಯ ಬಡ್ಡಿ ದರ ಎಷ್ಟು?", "post-office-savings-schemes.pdf"),
    ("indic_native", "ಕಿಸಾನ್ ವಿಕಾಸ್ ಪತ್ರ ಎಷ್ಟು ತಿಂಗಳಲ್ಲಿ ದುಪ್ಪಟ್ಟಾಗುತ್ತದೆ?", "post-office-savings-schemes.pdf"),
    ("indic_native", "મારા પીએફના પૈસા ક્યારે મળશે?", "epfo-pf-withdrawal.md"),
    ("indic_native", "આધાર કાર્ડમાં મોબાઇલ નંબર કેવી રીતે બદલવો?", "aadhaar-update.md"),
    ("indic_native", "સુકન્યા સમૃદ્ધિ યોજનાનો વ્યાજ દર કેટલો છે?", "post-office-savings-schemes.pdf"),
    ("indic_native", "ਮੇਰੇ ਪੀਐਫ ਦੇ ਪੈਸੇ ਕਦੋਂ ਮਿਲਣਗੇ?", "epfo-pf-withdrawal.md"),
    ("indic_native", "ਸੁਕੰਨਿਆ ਸਮ੍ਰਿਧੀ ਯੋਜਨਾ ਦੀ ਵਿਆਜ ਦਰ ਕਿੰਨੀ ਹੈ?", "post-office-savings-schemes.pdf"),
    ("indic_native", "എന്റെ പിഎഫ് പണം എപ്പോൾ ലഭിക്കും?", "epfo-pf-withdrawal.md"),
    ("indic_native", "സുകന്യ സമൃദ്ധി യോജനയുടെ പലിശ നിരക്ക് എത്രയാണ്?", "post-office-savings-schemes.pdf"),
    ("indic_native", "ମୋର ପିଏଫ ଟଙ୍କା କେବେ ମିଳିବ?", "epfo-pf-withdrawal.md"),
    ("indic_native", "ସୁକନ୍ୟା ସମୃଦ୍ଧି ଯୋଜନାର ସୁଧ ହାର କେତେ?", "post-office-savings-schemes.pdf"),
    # ---------------- Romanized other Indian languages ----------------
    ("romanized_indic", "en PF panam eppo varum?", "epfo-pf-withdrawal.md"),
    ("romanized_indic", "amar PF taka kobe pabo?", "epfo-pf-withdrawal.md"),
    ("romanized_indic", "maza PF paisa kadhi milel?", "epfo-pf-withdrawal.md"),
]

# Queries whose extractive answer summary must contain a specific fact.
ANSWER_CHECKS = {
    "What is the interest rate on a 5-Year Time Deposit?": "7.5%",
    "What is the corrected interest rate for the 1-Year Time Deposit?": "7.1%",
    "What is the minimum deposit for a Sukanya Samriddhi Yojana account?": "Rs 250",
    "What is the maturity period of Kisan Vikas Patra?": "115 months",
    "What is the interest rate of the Post Office Monthly Income Scheme?": "7.4%",
    "What is the interest rate on the 15-Year Public Provident Fund?": "7.1%",
    "When can a Sukanya Samriddhi account be closed prematurely?": "18",
    "What documents are needed to open a post office time deposit account?": "Aadhaar",
    "Premature closure of National Savings Certificate": "National Savings Certificate",
    "What is the tax benefit on National Savings Certificate?": "80C",
    "1 saal ki time deposit par kitna interest rate milta hai?": "7.1%",
    "5 saal ki time deposit par kitna interest milta hai?": "7.5%",
    "post office savings account ka interest rate kitna hai?": "4.0%",
    "Sukanya Samriddhi Yojana interest rate kya hai?": "8.2%",
    "Kisan Vikas Patra kitne saal mein double hota hai?": "115 months",
    "Kisan Vikas Patra kitne mahine mein double hota hai?": "115 months",
    "PPF ka interest rate kya hai?": "7.1%",
    "Post Office Monthly Income Scheme interest rate": "7.4%",
    "Sukanya Samriddhi account kab close kar sakte hain?": "18",
    "post office time deposit account kaise khole": "Aadhaar",
    "एक साल की टाइम डिपॉजिट पर कितना ब्याज मिलता है?": "7.1%",
    "सुकन्या समृद्धि योजना की ब्याज दर क्या है?": "8.2%",
    "पीपीएफ की ब्याज दर क्या है?": "7.1%",
    "पोस्ट ऑफिस टाइम डिपॉजिट खाता कैसे खोलें?": "Aadhaar",
    "सुकन्या समृद्धि खाता कब बंद किया जा सकता है?": "18",
    "সুকন্যা সমৃদ্ধি যোজনার সুদের হার কত?": "8.2%",
    "சுகன்யா சம்ரித்தி திட்டத்தின் வட்டி விகிதம் என்ன?": "8.2%",
    "சுகன்யா சம்ரித்தி கணக்கை எப்போது முன்கூட்டியே மூடலாம்?": "18",
    "సుకన్య సమృద్ధి యోజన వడ్డీ రేటు ఎంత?": "8.2%",
    "ಸುಕನ್ಯಾ ಸಮೃದ್ಧಿ ಯೋಜನೆಯ ಬಡ್ಡಿ ದರ ಎಷ್ಟು?": "8.2%",
    "સુકન્યા સમૃદ્ધિ યોજનાનો વ્યાજ દર કેટલો છે?": "8.2%",
    "ਸੁਕੰਨਿਆ ਸਮ੍ਰਿਧੀ ਯੋਜਨਾ ਦੀ ਵਿਆਜ ਦਰ ਕਿੰਨੀ ਹੈ?": "8.2%",
    "സുകന്യ സമൃദ്ധി യോജനയുടെ പലിശ നിരക്ക് എത്രയാണ്?": "8.2%",
    "ସୁକନ୍ୟା ସମୃଦ୍ଧି ଯୋଜନାର ସୁଧ ହାର କେତେ?": "8.2%",
}

CORRECTION_DOC = "savings-schemes-corrigendum.md"
PDF_DOC = "post-office-savings-schemes.pdf"


def build(chunk_size=500, chunk_overlap=100):
    retriever = Retriever(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    retriever.add_directory(ROOT / "docs")
    return retriever


def _empty_bucket():
    return {
        "n": 0,
        "top1": 0,
        "recall3": 0,
        "mrr": 0.0,
        "citation": 0,
        "answer_present": 0,
        "answer_doc": 0,
        "highlight": 0,
        "correction_n": 0,
        "correction_ok": 0,
        "table_n": 0,
        "table_ok": 0,
        "term_n": 0,
        "term_ok": 0,
    }


def evaluate(retriever, queries, top_k=3):
    overall = _empty_bucket()
    by_category = defaultdict(_empty_bucket)
    misses = []
    term_failures = []
    for category, query, expected in queries:
        response = retriever.search(query, top_k=top_k)
        ranked = [r.doc_id for r in response.results]
        top = response.results[0] if response.results else None
        answer = response.answer
        buckets = (overall, by_category[category])
        for bucket in buckets:
            bucket["n"] += 1
            if ranked and ranked[0] == expected:
                bucket["top1"] += 1
            if expected in ranked:
                bucket["recall3"] += 1
                bucket["mrr"] += 1.0 / (ranked.index(expected) + 1)

            # Citation + source link on the top-ranked chunk.
            citation_ok = False
            if top is not None and top.citation and top.source_link:
                citation_ok = True
                if top.page_start:
                    citation_ok = (
                        f"p. {top.page_start}" in top.citation
                        and top.source_link.endswith(f"#page={top.page_start}")
                    )
                else:
                    citation_ok = top.source_link.startswith(("file:///", "http://", "https://"))
            if citation_ok:
                bucket["citation"] += 1

            answer_present = bool(
                answer is not None and answer.mode != "none" and answer.summary
            )
            if answer_present:
                bucket["answer_present"] += 1
                if answer.primary_source is not None and answer.primary_source.doc_id == expected:
                    bucket["answer_doc"] += 1
                if (
                    answer.highlights
                    and answer.highlights[0].primary
                    and any(seg.highlight for seg in answer.summary_segments)
                ):
                    bucket["highlight"] += 1

            if expected == CORRECTION_DOC:
                bucket["correction_n"] += 1
                if (
                    top is not None
                    and top.is_correction
                    and top.correction_boost > 0.0
                    and answer_present
                    and answer.primary_source is not None
                    and answer.primary_source.is_correction
                ):
                    bucket["correction_ok"] += 1

            if expected == PDF_DOC and top is not None and top.kind == "table":
                bucket["table_n"] += 1
                if (
                    answer_present
                    and answer.table is not None
                    and answer.table.highlighted_rows
                    and answer.table.page_start == top.page_start
                ):
                    bucket["table_ok"] += 1

            needle = ANSWER_CHECKS.get(query)
            if needle is not None:
                bucket["term_n"] += 1
                if answer_present and needle.lower() in answer.summary.lower():
                    bucket["term_ok"] += 1

        if not ranked or ranked[0] != expected:
            misses.append((category, query, expected, ranked, response))
        needle = ANSWER_CHECKS.get(query)
        if needle is not None and not (
            answer is not None and needle.lower() in (answer.summary or "").lower()
        ):
            term_failures.append((category, query, needle, answer.summary if answer else ""))
    return overall, by_category, misses, term_failures


def fmt(bucket):
    n = bucket["n"] or 1
    return (
        f"top1={bucket['top1'] / n:5.1%}  "
        f"recall@3={bucket['recall3'] / n:5.1%}  "
        f"mrr={bucket['mrr'] / n:.3f}"
    )


def fmt_answers(bucket):
    n = bucket["n"] or 1
    parts = [
        f"cited={bucket['citation'] / n:5.1%}",
        f"answer={bucket['answer_present'] / n:5.1%}",
        f"answer-doc={bucket['answer_doc'] / n:5.1%}",
        f"highlight={bucket['highlight'] / n:5.1%}",
    ]
    if bucket["correction_n"]:
        parts.append(
            f"corrections={bucket['correction_ok']}/{bucket['correction_n']}"
        )
    if bucket["table_n"]:
        parts.append(f"tables={bucket['table_ok']}/{bucket['table_n']}")
    if bucket["term_n"]:
        parts.append(f"answer-facts={bucket['term_ok']}/{bucket['term_n']}")
    return "  ".join(parts)


def main():
    print(f"Corpus: {ROOT / 'docs'}")
    print(f"Queries: {len(QUERIES)}")
    configs = [
        ("raw only (no translit, no lexical)", QueryAnalyzer(transliterate_romanized=False), 0.0),
        ("raw + transliterated views", QueryAnalyzer(transliterate_romanized=True), 0.0),
        ("hybrid default (views + enhanced lexical)", QueryAnalyzer(transliterate_romanized=True), 0.10),
    ]
    for name, analyzer, weight in configs:
        retriever = Retriever(analyzer=analyzer, lexical_weight=weight)
        retriever.add_directory(ROOT / "docs")
        stats = retriever.stats()
        overall, by_category, misses, term_failures = evaluate(retriever, QUERIES)
        print()
        print(f"== {name} ==")
        print(f"   chunks={stats['num_chunks']} docs={stats['num_documents']} dim={stats['dimension']}")
        print(f"   ALL            {fmt(overall)}")
        for category in ("english", "hinglish", "hindi", "indic_native", "romanized_indic"):
            if category in by_category:
                print(f"   {category:<14} {fmt(by_category[category])}")
        if weight == 0.10:
            print(f"   Answers        {fmt_answers(overall)}")
            print("\n   Misses at rank 1 for the default configuration:")
            for category, query, expected, ranked, response in misses:
                best = ranked[0] if ranked else "(none)"
                print(f"   - [{category}] {query!r}\n       expected={expected} got={best}")
                if response.analysis.transliterated:
                    print(f"       translit={response.analysis.transliterated}")
            print(f"   ({len(misses)} queries did not rank the expected document first)")
            print("\n   Answer-fact checks that failed for the default configuration:")
            for category, query, needle, summary in term_failures:
                print(f"   - [{category}] {query!r}\n       expected {needle!r} in answer, got: {summary[:160]!r}")
            print(f"   ({len(term_failures)} of {len(ANSWER_CHECKS)} answer-fact checks failed)")


if __name__ == "__main__":
    main()
