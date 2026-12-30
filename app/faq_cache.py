"""
faq_cache.py — Semantic FAQ fast-path and runtime answer cache for low-latency voice calls.

Serves verified IIIT-NR answers in English, Hindi, and Chhattisgarhi with near-zero
retrieval and LLM latency while protecting against multi-turn follow-up false hits
and topic mismatches (e.g. M.Tech fees vs B.Tech fees, faculty queries).
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from app.entity_normalizer import mentions_faculty_name, normalize_query_for_retrieval
from app.query_rewriter import needs_rewrite

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CuratedFaqEntry:
    faq_id: str
    exemplars: tuple[str, ...]
    answers: dict[str, str]
    blocked_keywords: tuple[str, ...] = ()
    required_any_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class FaqHit:
    faq_id: str
    answer: str
    score: float
    source: str  # "curated" | "runtime"


@dataclass
class _RuntimeCacheEntry:
    query: str
    norm_query: str
    language: str
    answer: str
    vector: np.ndarray | None
    created_at: float


# Curated answers verified from official IIIT-NR documents in data/, written in
# phone-friendly spoken words without raw digits so local TTS vocalizes cleanly.
CURATED_FAQS: tuple[CuratedFaqEntry, ...] = (
    CuratedFaqEntry(
        faq_id="btech_fees",
        exemplars=(
            "What is the B.Tech fee structure at IIIT Naya Raipur?",
            "What are the college fees at IIIT Naya Raipur?",
            "How much is B.Tech CSE tuition fee per semester?",
            "College की फीस कितनी है?",
            "IIIT नया रायपुर में कितनी फीस लगती है?",
            "कॉलेज की फीस कितनी है?",
            "कॉलेज के फीस कतेक हावे?",
            "बीटेक की फीस कितनी है?",
            "आईआईआईटी नया रायपुर में बीटेक सीएसई की फीस कितनी लगती है?",
            "बीटेक के फीस कतेक हावे?",
            "आईआईआईटी नया रायपुर म बीटेक फीस कतेक लगही?",
        ),
        answers={
            "english": (
                "At IIIT Naya Raipur, B.Tech tuition fee is ninety thousand rupees and "
                "academic and student welfare fee is twenty thousand rupees per semester. "
                "Including fifteen thousand rupees hostel fee and twenty-five thousand rupees mess advance, "
                "the total fee from the second semester onwards is one lakh fifty thousand rupees, "
                "and first semester total is one lakh eighty-one thousand rupees including one-time fees."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर में बीटेक की ट्यूशन फीस नब्बे हज़ार रुपये और शैक्षणिक व छात्र कल्याण शुल्क "
                "बीस हज़ार रुपये प्रति सेमेस्टर है। पंद्रह हज़ार रुपये हॉस्टल फीस और पच्चीस हज़ार रुपये मेस एडवांस "
                "मिलाकर दूसरे सेमेस्टर से कुल शुल्क एक लाख पचास हज़ार रुपये प्रति सेमेस्टर है, जबकि पहले सेमेस्टर में "
                "एकमुश्त शुल्क सहित कुल एक लाख इक्यासी हज़ार रुपये लगते हैं।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म बीटेक के ट्यूशन फीस नब्बे हजार रुपिया अउ शैक्षणिक शुल्क बीस हजार रुपिया "
                "हर सेमेस्टर हे। पंदरा हजार रुपिया हॉस्टल फीस अउ पच्चीस हजार रुपिया मेस एडवांस मिलाके दूसर सेमेस्टर ले "
                "कुल फीस एक लाख पचास हजार रुपिया लगही, अउ पहिला सेमेस्टर म एकमुश्त शुल्क मिलाके एक लाख इक्यासी हजार रुपिया लगथे।"
            ),
        },
        blocked_keywords=(
            "mtech", "m.tech", "एमटेक", "phd", "ph.d", "पीएचडी",
            "guesthouse", "guest house", "गेस्ट हाउस", "cmit", "application", "आवेदन",
            "vocational", "वोकेशनल", "training", "ट्रेनिंग",
        ),
        required_any_keywords=(
            "fee", "fees", "tuition", "फीस", "शुल्क", "ट्यूशन", "रुपिया", "रुपये", "खर्च",
        ),
    ),
    CuratedFaqEntry(
        faq_id="hostel_mess_fees",
        exemplars=(
            "What is the hostel fee and mess charge?",
            "How much are hostel and mess fees per semester?",
            "हॉस्टल की फीस और मेस चार्ज कितना है?",
            "छात्रावास का शुल्क और मेस का खर्च कितना लगता है?",
            "हॉस्टल के फीस कतेक हे अउ मेस चार्ज कतेक लगही?",
            "छात्रावास के फीस कतेक हावे?",
        ),
        answers={
            "english": (
                "At IIIT Naya Raipur, the hostel fee is fifteen thousand rupees and the mess advance "
                "is twenty-five thousand rupees per semester, making a total of forty thousand rupees per semester. "
                "It is a fully residential campus with separate boys and girls hostels equipped with high-speed Wi-Fi."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर में हॉस्टल की फीस पंद्रह हज़ार रुपये और मेस एडवांस पच्चीस हज़ार रुपये "
                "प्रति सेमेस्टर है, यानी कुल चालीस हज़ार रुपये प्रति सेमेस्टर लगते हैं। "
                "यह पूरी तरह आवासीय परिसर है जहाँ लड़कों और लड़कियों के लिए अलग-अलग हॉस्टल और हाई-स्पीड वाई-फाई उपलब्ध है।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म हॉस्टल के फीस पंदरा हजार रुपिया अउ मेस एडवांस पच्चीस हजार रुपिया हर सेमेस्टर हे, "
                "मतलब कुल चालीस हजार रुपिया लगही। ये पूरा आवासीय परिसर हे जिहाँ लइका अउ नोनीमन बर अलग-अलग हॉस्टल अउ वाई-फाई के सुविधा हावे।"
            ),
        },
        blocked_keywords=("guesthouse", "guest house", "गेस्ट हाउस", "curfew", "कर्फ्यू", "gate pass"),
        required_any_keywords=("hostel", "mess", "छात्रावास", "हॉस्टल", "मेस"),
    ),
    CuratedFaqEntry(
        faq_id="btech_seats_quotas",
        exemplars=(
            "How many B.Tech seats and quotas are there at IIIT Naya Raipur?",
            "What is the reservation quota for Chhattisgarh, All India, and NTPC?",
            "बीटेक में कितनी सीटें हैं और कौन-कौन से कोटा हैं?",
            "छत्तीसगढ़ कोटा और ऑल इंडिया कोटा में कितनी सीटें हैं?",
            "बीटेक म कतेक सीट हावे अउ कोटा कइसे बांटे गे हे?",
        ),
        answers={
            "english": (
                "IIIT Naya Raipur offers B.Tech in Computer Science and Engineering, Data Science and Artificial Intelligence, "
                "and Electronics and Communication Engineering, with ninety base seats per branch plus supernumerary seats. "
                "Fifty percent of seats are reserved under the Chhattisgarh State Quota, thirty-five percent under the All-India Quota "
                "filled through JoSAA, and fifteen percent under the NTPC Quota."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर में कंप्यूटर साइंस, डेटा साइंस एंड एआई और इलेक्ट्रॉनिक्स एंड कम्युनिकेशन में "
                "बीटेक की हर शाखा में नब्बे मुख्य सीटें और अतिरिक्त सुपरन्यूमेरी सीटें हैं। "
                "इनमें पचास प्रतिशत सीटें छत्तीसगढ़ राज्य कोटा, पैंतीस प्रतिशत ऑल इंडिया जोसा कोटा और "
                "पंद्रह प्रतिशत एनटीपीसी कोटा के अंतर्गत भरी जाती हैं।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म कंप्यूटर साइंस, डेटा साइंस अउ इलेक्ट्रॉनिक्स के हर शाखा म नब्बे मुख्य सीट अउ कुछ अतिरिक्त सीट हावे। "
                "एमा पचास प्रतिशत सीट छत्तीसगढ़ कोटा, पैंतीस प्रतिशत ऑल इंडिया जोसा कोटा अउ पंदरा प्रतिशत एनटीपीसी कोटा बर आरक्षित हे।"
            ),
        },
        blocked_keywords=("mtech", "m.tech", "एमटेक", "phd", "पीएचडी"),
        required_any_keywords=("seat", "seats", "quota", "reservation", "सीट", "सीटें", "कोटा", "आरक्षण"),
    ),
    CuratedFaqEntry(
        faq_id="btech_eligibility",
        exemplars=(
            "What are the eligibility criteria for B.Tech admission?",
            "How do I get admission in B.Tech at IIIT Naya Raipur?",
            "बीटेक एडमिशन के लिए क्या योग्यता और नियम हैं?",
            "बीटेक में प्रवेश कैसे मिलता है?",
            "बीटेक म एडमिशन कइसे मिलही अउ का योग्यता चाही?",
        ),
        answers={
            "english": (
                "B.Tech admissions at IIIT Naya Raipur are strictly based on JEE Main rank. "
                "Under the Chhattisgarh State Quota, candidates must pass tenth and twelfth from schools in Chhattisgarh "
                "with at least fifty percent aggregate marks in Physics, Chemistry, and Mathematics, "
                "or forty-five percent for reserved categories. All-India and NTPC seats follow JoSAA guidelines."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर में बीटेक प्रवेश पूरी तरह जेईई मेन रैंक के आधार पर होता है। "
                "छत्तीसगढ़ राज्य कोटा के लिए अभ्यर्थी का दसवीं और बारहवीं छत्तीसगढ़ के विद्यालय से उत्तीर्ण होना "
                "और भौतिकी, रसायन तथा गणित में न्यूनतम पचास प्रतिशत अंक या आरक्षित वर्ग के लिए पैंतालीस प्रतिशत अंक आवश्यक हैं। "
                "ऑल इंडिया और एनटीपीसी कोटा में जोसा के नियम लागू होते हैं।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म बीटेक एडमिशन पूरा जेईई मेन रैंक ले मिलथे। "
                "छत्तीसगढ़ कोटा बर लइका ला दसवीं अउ बारहवीं छत्तीसगढ़ के स्कूल ले पास होना अउ फिजिक्स, केमिस्ट्री, गणित म "
                "कम से कम पचास प्रतिशत नंबर, अउ आरक्षित वर्ग बर पैंतालीस प्रतिशत नंबर चाही। ऑल इंडिया कोटा बर जोसा के नियम लागू होथे।"
            ),
        },
        blocked_keywords=(
            "mtech", "m.tech", "एमटेक", "phd", "पीएचडी", "gate", "गेट",
            "form", "फॉर्म", "application", "आवेदन", "fee", "fees", "फीस",
        ),
        required_any_keywords=("eligib", "criteria", "admission", "jee", "योग्यता", "प्रवेश", "एडमिशन", "जेईई"),
    ),
    CuratedFaqEntry(
        faq_id="programs_offered",
        exemplars=(
            "What programs and courses are offered at IIIT Naya Raipur?",
            "Which B.Tech, M.Tech, and Ph.D. courses are available?",
            "आईआईआईटी नया रायपुर में कौन-कौन से कोर्स और प्रोग्राम हैं?",
            "आईआईआईटी नया रायपुर में कौन-कौन सी पढ़ाई उपलब्ध है?",
            "संस्थान में कौन से पाठ्यक्रम उपलब्ध हैं?",
            "आईआईआईटी नया रायपुर म कोन-कोन से कोर्स पढ़ाए जाथे?",
        ),
        answers={
            "english": (
                "IIIT Naya Raipur offers four-year B.Tech programs in Computer Science and Engineering, "
                "Electronics and Communication Engineering, and Data Science and Artificial Intelligence. "
                "At the postgraduate and doctoral levels, it offers two-year M.Tech programs in CSE and ECE, "
                "M.Tech in DSAI with CMIT Fellowship, M.S. by Research, and Ph.D. programs across engineering, sciences, and management."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर में चार वर्षीय बीटेक पाठ्यक्रम कंप्यूटर साइंस, इलेक्ट्रॉनिक्स एंड कम्युनिकेशन और डेटा साइंस एंड एआई में उपलब्ध हैं। "
                "इसके अलावा दो वर्षीय एमटेक पाठ्यक्रम, एमएस बाय रिसर्च, और इंजीनियरिंग, विज्ञान तथा प्रबंधन विषयों में पीएचडी कार्यक्रम संचालित किए जाते हैं।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म चार साल के बीटेक कोर्स कंप्यूटर साइंस, इलेक्ट्रॉनिक्स अउ डेटा साइंस म उपलब्ध हे। "
                "एखर संग दो साल के एमटेक, एमएस बाय रिसर्च अउ कई विषय म पीएचडी कार्यक्रम भी चलाए जाथे।"
            ),
        },
        blocked_keywords=(
            "fee", "fees", "फीस", "cutoff", "रैंक", "placement", "प्लेसमेंट", "syllabus",
            "dispensary", "डिस्पेंसरी", "hospital", "हॉस्पिटल", "अस्पताल",
            "medical", "मेडिकल", "ambulance", "एंबुलेंस", "hostel", "हॉस्टल",
            "अलावा", "छोड़के", "extracurricular", "club", "क्लब", "sports", "खेलकूद",
        ),
        required_any_keywords=(
            "program", "course", "branch", "degree", "कोर्स", "प्रोग्राम",
            "पाठ्यक्रम", "ब्रांच", "पढ़ाई", "पढाई",
        ),
    ),
    CuratedFaqEntry(
        faq_id="campus_location_helpline",
        exemplars=(
            "Where is IIIT Naya Raipur located and what is the helpline number?",
            "What is the campus address and contact number of IIIT Naya Raipur?",
            "How far is the college campus from Raipur city?",
            "कॉलेज रायपुर से कितनी दूर है?",
            "कॉलेज रायपुर ले कतेक दूरिहा हवय?",
            "आईआईआईटी नया रायपुर कहाँ स्थित है और हेल्पलाइन नंबर क्या है?",
            "संस्थान का पता और संपर्क नंबर बताइए?",
            "आईआईआईटी नया रायपुर कहाँ स्थित हे अउ संपर्क नंबर का हावे?",
        ),
        answers={
            "english": (
                "Doctor Shyama Prasad Mukherjee IIIT Naya Raipur is located at Plot Seven, Sector Twenty-Four, "
                "near Purkhoti Muktangan, Atal Nagar, Nava Raipur, Chhattisgarh, about twenty-five kilometers from Raipur Railway Station "
                "and twelve kilometers from Raipur Airport. The institute helpline number is zero seven seven one, two four seven, four one eight two "
                "on working days between nine thirty AM and six PM."
            ),
            "hindi": (
                "डॉक्टर श्यामा प्रसाद मुखर्जी आईआईआईटी नया रायपुर, प्लॉट सात, सेक्टर चौबीस, पुरखौती मुक्तांगन के पास, अटल नगर, नवा रायपुर, छत्तीसगढ़ में स्थित है। "
                "यह रायपुर रेलवे स्टेशन से लगभग पच्चीस किलोमीटर और हवाई अड्डे से बारह किलोमीटर दूर है। "
                "संस्थान का हेल्पलाइन नंबर शून्य सात सात एक, दो चार सात, चार एक आठ दो है, जो कार्यदिवसों में सुबह साढ़े नौ से शाम छह बजे तक उपलब्ध रहता है।"
            ),
            "chhattisgarhi": (
                "डॉक्टर श्यामा प्रसाद मुखर्जी आईआईआईटी नया रायपुर, प्लॉट सात, सेक्टर चौबीस, पुरखौती मुक्तांगन के पास, अटल नगर, नवा रायपुर म स्थित हे। "
                "ये रायपुर स्टेशन ले लगभग पच्चीस किलोमीटर अउ एयरपोर्ट ले बारह किलोमीटर दूरिहा हे। "
                "हेल्पलाइन नंबर शून्य सात सात एक, दो चार सात, चार एक आठ दो हावे।"
            ),
        },
        blocked_keywords=(
            "admission", "प्रवेश", "ambulance", "एंबुलेंस",
            "hospital", "हॉस्पिटल", "अस्पताल", "dispensary", "डिस्पेंसरी",
            "medical", "मेडिकल", "doctor", "डॉक्टर",
        ),
        required_any_keywords=(
            "location", "located", "address", "helpline", "contact", "station",
            "airport", "distance", "situated", "far", "कहाँ", "पता", "स्थित",
            "हेल्पलाइन", "संपर्क", "स्टेशन", "एयरपोर्ट", "दूर", "दूरी", "दूरिहा",
        ),
    ),
    CuratedFaqEntry(
        faq_id="placements_overview",
        exemplars=(
            "How are the placements and median package at IIIT Naya Raipur?",
            "What are the placement statistics and top recruiting companies?",
            "आईआईआईटी नया रायपुर का प्लेसमेंट कैसा है और कौन सी कंपनियाँ आती हैं?",
            "प्लेसमेंट का औसत और मीडियन पैकेज कितना है?",
            "इहाँ प्लेसमेंट कइसन हावे अउ कोन-कोन कंपनी आथे?",
        ),
        answers={
            "english": (
                "In the B.Tech placement highlights, IIIT Naya Raipur recorded over one hundred ten offers from more than sixty companies, "
                "with a median package of fourteen point five lakh rupees per annum. "
                "The average package for the top fifty percent is twenty-five point four six lakh rupees per annum, "
                "and major recruiters include Amazon, Google, DE Shaw, Swiggy, American Express, and Cadence."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर के बीटेक प्लेसमेंट में साठ से अधिक कंपनियों से एक सौ दस से ज्यादा ऑफर मिले हैं। "
                "यहाँ मीडियन पैकेज साढ़े चौदह लाख रुपये प्रति वर्ष और शीर्ष पचास प्रतिशत विद्यार्थियों का औसत पैकेज लगभग पच्चीस दशमलव चार छह लाख रुपये है। "
                "प्रमुख कंपनियों में अमेज़न, गूगल, डीई शॉ, स्विगी, अमेरिकन एक्सप्रेस और कैडेंस शामिल हैं।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर के बीटेक प्लेसमेंट म साठ ले ज्यादा कंपनी मन ले एक सौ दस ले ज्यादा ऑफर मिले हे। "
                "मीडियन पैकेज साढ़े चौदह लाख रुपिया साल के हावे अउ प्रमुख कंपनी म अमेज़न, गूगल, डीई शॉ अउ स्विगी शामिल हे।"
            ),
        },
        blocked_keywords=("mtech", "m.tech", "एमटेक"),
        required_any_keywords=(
            "placement", "package", "ctc", "recruiter", "compan",
            "प्लेसमेंट", "पैकेज", "कंपनी", "कंपनियाँ",
        ),
    ),
    CuratedFaqEntry(
        faq_id="medical_facilities",
        exemplars=(
            "What medical, dispensary, and nearest hospital or ambulance facilities are available on campus?",
            "Which hospitals in Raipur are nearest to IIIT Naya Raipur?",
            "कैंपस में मेडिकल, डिस्पेंसरी और एंबुलेंस की क्या सुविधा है?",
            "आईआईआईटी नया रायपुर के सबसे पास वाले अस्पताल और डिस्पेंसरी का क्या नाम है?",
            "कैंपस म दवाई, डिस्पेंसरी, डॉक्टर अउ एंबुलेंस के का सुविधा हे?",
        ),
        answers={
            "english": (
                "IIIT Naya Raipur has an on-campus Medical Dispensary and Health Center staffed by a resident doctor, "
                "nurse, and emergency medical attendant for outpatient care and first aid. "
                "A twenty-four-by-seven emergency ambulance is also stationed on campus for rapid transfer to premier hospitals in Raipur, "
                "including AIIMS Raipur and Balaji Hospital."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर के परिसर में मेडिकल डिस्पेंसरी और स्वास्थ्य केंद्र है, जहाँ स्थायी डॉक्टर, नर्स और आपातकालीन चिकित्सा सहायक उपलब्ध रहते हैं। "
                "परिसर में चौबीसों घंटे आपातकालीन एंबुलेंस की सुविधा भी है, जो आपात स्थिति में एम्स रायपुर और बालाजी हॉस्पिटल जैसे प्रमुख अस्पतालों तक पहुँचाती है।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर के कैंपस म मेडिकल डिस्पेंसरी अउ स्वास्थ्य केंद्र हावे, जिहाँ डॉक्टर अउ नर्स हमेशा रहिथें। "
                "आपात स्थिति बर चौबीसों घंटा एंबुलेंस भी हे, जेमा एम्स रायपुर अउ बालाजी अस्पताल जइसन बड़े अस्पताल तक तुरंत ले जाया जाथे।"
            ),
        },
        blocked_keywords=("certificate", "प्रमाणीकरण", "प्रोफॉर्मा"),
        required_any_keywords=(
            "medical", "ambulance", "dispensary", "health", "hospital",
            "मेडिकल", "एंबुलेंस", "एम्बुलेंस", "डिस्पेंसरी", "स्वास्थ्य",
            "अस्पताल", "हॉस्पिटल", "दवाई",
        ),
    ),
    CuratedFaqEntry(
        faq_id="application_fee",
        exemplars=(
            "What is the application fee for B.Tech admission at IIIT Naya Raipur?",
            "How much is the online admission form fee?",
            "बीटेक आवेदन फॉर्म की फीस कितनी है?",
            "एडमिशन के लिए एप्लीकेशन फीस कितनी लगती है?",
            "आवेदन फॉर्म भरे के फीस कतेक लगही?",
        ),
        answers={
            "english": (
                "Candidates applying under the Chhattisgarh State Quota or NTPC Quota must pay a non-refundable online application fee "
                "of five hundred rupees through the IIIT Naya Raipur admission portal. "
                "For admission queries, you can also call zero seven seven one, two four seven, four zero four zero."
            ),
            "hindi": (
                "छत्तीसगढ़ राज्य कोटा या एनटीपीसी कोटा के अंतर्गत आवेदन करने वाले विद्यार्थियों को प्रवेश पोर्टल के माध्यम से "
                "पाँच सौ रुपये का ऑनलाइन आवेदन शुल्क जमा करना होता है। "
                "प्रवेश से जुड़े सवालों के लिए आप शून्य सात सात एक, दो चार सात, चार शून्य चार शून्य पर संपर्क कर सकते हैं।"
            ),
            "chhattisgarhi": (
                "छत्तीसगढ़ कोटा या एनटीपीसी कोटा म आवेदन करे बर ऑनलाइन पोर्टल ले पाँच सौ रुपिया आवेदन फीस जमा करना पड़थे। "
                "अधिक जानकारी बर शून्य सात सात एक, दो चार सात, चार शून्य चार शून्य म संपर्क कर सकथो।"
            ),
        },
        blocked_keywords=(
            "hostel", "हॉस्टल", "tuition", "ट्यूशन", "mess", "मेस",
            "mtech", "m.tech", "एमटेक", "phd", "ph.d", "पीएचडी", "fee structure",
        ),
        required_any_keywords=("application", "form", "आवेदन", "एप्लीकेशन", "फॉर्म"),
    ),
    CuratedFaqEntry(
        faq_id="hostel_curfew_rules",
        exemplars=(
            "Are day scholars allowed and what is the hostel curfew timing?",
            "What are the hostel night gate pass and curfew rules?",
            "क्या डे स्कॉलर की अनुमति है और हॉस्टल का कर्फ्यू टाइम क्या है?",
            "हॉस्टल में रात को आने का समय और गेट पास का नियम क्या है?",
            "हॉस्टल म रात के कर्फ्यू टाइम अउ गेट पास के का नियम हे?",
        ),
        answers={
            "english": (
                "All programs at IIIT Naya Raipur are one hundred percent residential, so day scholars are not permitted even from the Naya Raipur region. "
                "The mandatory night hostel curfew is ten PM, and students leaving campus overnight or for weekends must obtain an approved Night Gate Pass from the Hostel Warden."
            ),
            "hindi": (
                "आईआईआईटी नया रायपुर के सभी पाठ्यक्रम पूरी तरह आवासीय हैं, इसलिए स्थानीय विद्यार्थियों को भी हॉस्टल में रहना अनिवार्य है और डे स्कॉलर की अनुमति नहीं है। "
                "हॉस्टल का रात्रि कर्फ्यू समय रात दस बजे है, और बाहर जाने के लिए वार्डन से स्वीकृत नाइट गेट पास लेना आवश्यक होता है।"
            ),
            "chhattisgarhi": (
                "आईआईआईटी नया रायपुर म सबो पढ़ाई पूरा आवासीय हे, एखर सेती डे स्कॉलर के अनुमति नइ हे। "
                "रात दस बजे हॉस्टल कर्फ्यू के समय हे, अउ बाहर जाए बर वार्डन ले नाइट गेट पास लेना जरूरी होथे।"
            ),
        },
        blocked_keywords=("fee", "fees", "फीस", "mess", "मेस"),
        required_any_keywords=(
            "curfew", "day scholar", "gate pass", "residential",
            "कर्फ्यू", "डे स्कॉलर", "गेट पास", "आवासीय",
        ),
    ),
)


def _norm_key(text: str) -> str:
    cleaned = re.sub(r"[^\w\u0900-\u097F\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


class SemanticFaqCache:
    """Two-tier (curated static + runtime LRU) semantic FAQ cache."""

    def __init__(
        self,
        embed_fn: Callable[[Sequence[str]], list[list[float]]] | None = None,
        *,
        faq_threshold: float = 0.75,
        runtime_threshold: float = 0.90,
        max_runtime_entries: int = 128,
        runtime_ttl_s: float = 3600.0,
    ) -> None:
        self._embed_fn = embed_fn or self._default_embed_fn
        self.faq_threshold = faq_threshold
        self.runtime_threshold = runtime_threshold
        self.max_runtime_entries = max(1, max_runtime_entries)
        self.runtime_ttl_s = max(1.0, runtime_ttl_s)

        self._lock = threading.Lock()
        self._warmed = False
        self._exemplar_matrix: np.ndarray | None = None
        self._exemplar_entry_idx: list[int] = []
        self._exact_curated: dict[str, int] = {}
        self._runtime: OrderedDict[tuple[str, str], _RuntimeCacheEntry] = OrderedDict()

        for entry_idx, entry in enumerate(CURATED_FAQS):
            for ex in entry.exemplars:
                self._exact_curated[_norm_key(ex)] = entry_idx
                norm_ex = _norm_key(normalize_query_for_retrieval(ex))
                self._exact_curated.setdefault(norm_ex, entry_idx)

    @staticmethod
    def _default_embed_fn(texts: Sequence[str]) -> list[list[float]]:
        from app.llm_client import TASK_TYPE_QUERY, embed_texts

        return embed_texts(list(texts), task_type=TASK_TYPE_QUERY, batch_delay=0.0)

    @staticmethod
    def _to_unit_matrix(vectors: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    @staticmethod
    def _is_blocked(query_lower: str, blocked_keywords: tuple[str, ...]) -> bool:
        return any(kw in query_lower for kw in blocked_keywords)

    @staticmethod
    def _has_required_keyword(query_lower: str, required_keywords: tuple[str, ...]) -> bool:
        if not required_keywords:
            return True
        return any(kw in query_lower for kw in required_keywords)

    def warm_up(self) -> None:
        """Batch-embed all curated FAQ exemplars once."""
        with self._lock:
            if self._warmed:
                return
        texts: list[str] = []
        entry_indices: list[int] = []
        for entry_idx, entry in enumerate(CURATED_FAQS):
            for ex in entry.exemplars:
                texts.append(normalize_query_for_retrieval(ex))
                entry_indices.append(entry_idx)

        if not texts:
            with self._lock:
                self._warmed = True
            return

        vectors = self._embed_fn(texts)
        if not vectors or len(vectors) != len(texts):
            return
        matrix = self._to_unit_matrix(vectors)
        with self._lock:
            self._exemplar_matrix = matrix
            self._exemplar_entry_idx = entry_indices
            self._warmed = True

    def lookup(
        self,
        query: str,
        language: str,
        *,
        chat_history: list[dict] | None = None,
    ) -> FaqHit | None:
        """Return a fast-path curated or runtime answer if confidently matched."""
        cleaned = (query or "").strip()
        if not cleaned:
            return None

        normalized = normalize_query_for_retrieval(cleaned)
        if needs_rewrite(normalized, chat_history, translate_indic=False):
            return None
        if mentions_faculty_name(normalized):
            return None

        lang = (language or "hindi").strip().lower()
        norm_q = _norm_key(normalized)
        query_lower = f"{cleaned.lower()} {normalized.lower()}"

        # 1. Exact/normalized check (0 ms)
        entry_idx = self._exact_curated.get(_norm_key(cleaned))
        if entry_idx is None:
            entry_idx = self._exact_curated.get(norm_q)
        if entry_idx is not None:
            entry = CURATED_FAQS[entry_idx]
            answer = entry.answers.get(lang)
            if (
                answer
                and not self._is_blocked(query_lower, entry.blocked_keywords)
                and self._has_required_keyword(query_lower, entry.required_any_keywords)
            ):
                return FaqHit(faq_id=entry.faq_id, answer=answer, score=1.0, source="curated")

        now = time.monotonic()
        with self._lock:
            rt_exact = self._runtime.get((norm_q, lang))
            if rt_exact is not None:
                if now - rt_exact.created_at <= self.runtime_ttl_s:
                    self._runtime.move_to_end((norm_q, lang))
                    return FaqHit(
                        faq_id=f"runtime:{norm_q[:32]}",
                        answer=rt_exact.answer,
                        score=1.0,
                        source="runtime",
                    )
                self._runtime.pop((norm_q, lang), None)

        # 2. Semantic check via embeddings
        try:
            if not self._warmed:
                self.warm_up()
            q_vecs = self._embed_fn([normalized])
            if not q_vecs:
                return None
            q_vec = self._to_unit_matrix(q_vecs)[0]
        except Exception as exc:
            LOGGER.debug("SemanticFaqCache embedding skipped: %s", exc)
            return None

        with self._lock:
            ex_matrix = self._exemplar_matrix
            ex_indices = list(self._exemplar_entry_idx)
            runtime_items = [
                (k, v)
                for k, v in list(self._runtime.items())
                if v.language == lang and v.vector is not None and (now - v.created_at) <= self.runtime_ttl_s
            ]

        if ex_matrix is not None and len(ex_indices) == len(ex_matrix):
            sims = ex_matrix @ q_vec
            best_score = -1.0
            best_entry: CuratedFaqEntry | None = None
            for idx, score in enumerate(sims.tolist()):
                entry = CURATED_FAQS[ex_indices[idx]]
                if (
                    lang not in entry.answers
                    or self._is_blocked(query_lower, entry.blocked_keywords)
                    or not self._has_required_keyword(query_lower, entry.required_any_keywords)
                ):
                    continue
                if score > best_score:
                    best_score = float(score)
                    best_entry = entry
            if best_entry is not None and best_score >= self.faq_threshold:
                return FaqHit(
                    faq_id=best_entry.faq_id,
                    answer=best_entry.answers[lang],
                    score=best_score,
                    source="curated",
                )

        if runtime_items:
            best_rt_score = -1.0
            best_rt_entry: _RuntimeCacheEntry | None = None
            best_rt_key: tuple[str, str] | None = None
            for key, item in runtime_items:
                if item.vector is None or item.vector.shape != q_vec.shape:
                    continue
                score = float(np.dot(item.vector, q_vec))
                if score > best_rt_score:
                    best_rt_score = score
                    best_rt_entry = item
                    best_rt_key = key
            if best_rt_entry is not None and best_rt_score >= self.runtime_threshold:
                with self._lock:
                    if best_rt_key in self._runtime:
                        self._runtime.move_to_end(best_rt_key)
                return FaqHit(
                    faq_id=f"runtime:{best_rt_entry.norm_query[:32]}",
                    answer=best_rt_entry.answer,
                    score=best_rt_score,
                    source="runtime",
                )

        return None

    def put_runtime(self, query: str, language: str, answer: str) -> None:
        """Store a verified standalone answer in the bounded runtime cache."""
        cleaned = (query or "").strip()
        ans = (answer or "").strip()
        if not cleaned or not ans:
            return
        normalized = normalize_query_for_retrieval(cleaned)
        if mentions_faculty_name(normalized):
            return
        lang = (language or "hindi").strip().lower()
        norm_q = _norm_key(normalized)

        vec: np.ndarray | None = None
        try:
            q_vecs = self._embed_fn([normalized])
            if q_vecs:
                vec = self._to_unit_matrix(q_vecs)[0]
        except Exception:
            vec = None

        key = (norm_q, lang)
        entry = _RuntimeCacheEntry(
            query=cleaned,
            norm_query=norm_q,
            language=lang,
            answer=ans,
            vector=vec,
            created_at=time.monotonic(),
        )
        with self._lock:
            self._runtime[key] = entry
            self._runtime.move_to_end(key)
            while len(self._runtime) > self.max_runtime_entries:
                self._runtime.popitem(last=False)

    def clear_runtime_cache(self) -> None:
        """Clear runtime cached answers after a Knowledge Base update."""
        with self._lock:
            self._runtime.clear()
