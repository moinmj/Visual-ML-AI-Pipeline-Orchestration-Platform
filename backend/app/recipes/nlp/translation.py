import re
import json
import time
import threading
import urllib.request
import urllib.parse
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.core.logging import logger


# ----------------------------------------------------------------------
# BUILT-IN MULTILINGUAL DICTIONARY & OFFLINE TRANSLATION LEXICON
# Provides fast, deterministic, zero-dependency offline translation
# ----------------------------------------------------------------------

# Multi-word phrase translations (checked before single-word replacement)
PHRASE_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "es": {
        "thank you": "gracias",
        "thanks a lot": "muchas gracias",
        "good morning": "buenos días",
        "good afternoon": "buenas tardes",
        "good evening": "buenas noches",
        "good night": "buenas noches",
        "customer service": "servicio al cliente",
        "customer support": "soporte al cliente",
        "in progress": "en progreso",
        "out of stock": "agotado",
        "credit card": "tarjeta de crédito",
        "debit card": "tarjeta de débito",
        "terms of service": "términos de servicio",
        "privacy policy": "política de privacidad",
        "very good": "muy bueno",
        "not working": "no funciona",
        "free shipping": "envío gratis",
        "user manual": "manual de usuario",
        "high quality": "alta calidad",
        "low quality": "baja calidad",
        "money back": "devolución de dinero",
        "return policy": "política de devoluciones"
    },
    "fr": {
        "thank you": "merci",
        "thanks a lot": "merci beaucoup",
        "good morning": "bonjour",
        "good afternoon": "bon après-midi",
        "good evening": "bonsoir",
        "good night": "bonne nuit",
        "customer service": "service client",
        "customer support": "support client",
        "in progress": "en cours",
        "out of stock": "en rupture de stock",
        "credit card": "carte de crédit",
        "debit card": "carte de débit",
        "terms of service": "conditions d'utilisation",
        "privacy policy": "politique de confidentialité",
        "very good": "très bon",
        "not working": "ne fonctionne pas",
        "free shipping": "livraison gratuite",
        "user manual": "mode d'emploi",
        "high quality": "haute qualité",
        "low quality": "basse qualité",
        "money back": "remboursement",
        "return policy": "politique de retour"
    },
    "de": {
        "thank you": "danke",
        "thanks a lot": "vielen dank",
        "good morning": "guten morgen",
        "good afternoon": "guten tag",
        "good evening": "guten abend",
        "good night": "gute nacht",
        "customer service": "kundenservice",
        "customer support": "kundensupport",
        "in progress": "in bearbeitung",
        "out of stock": "nicht vorrätig",
        "credit card": "kreditkarte",
        "debit card": "debitkarte",
        "terms of service": "nutzungsbedingungen",
        "privacy policy": "datenschutzrichtlinie",
        "very good": "sehr gut",
        "not working": "funktioniert nicht",
        "free shipping": "kostenloser versand",
        "user manual": "benutzerhandbuch",
        "high quality": "hohe qualität",
        "low quality": "geringe qualität",
        "money back": "geld zurück",
        "return policy": "rückgaberichtlinie"
    },
    "it": {
        "thank you": "grazie",
        "thanks a lot": "molte grazie",
        "good morning": "buongiorno",
        "good afternoon": "buon pomeriggio",
        "good evening": "buonasera",
        "good night": "buonanotte",
        "customer service": "servizio clienti",
        "customer support": "assistenza clienti",
        "in progress": "in corso",
        "out of stock": "esaurito",
        "credit card": "carta di credito",
        "debit card": "carta di debito",
        "very good": "molto buono",
        "not working": "non funziona",
        "free shipping": "spedizione gratuita"
    },
    "pt": {
        "thank you": "obrigado",
        "thanks a lot": "muito obrigado",
        "good morning": "bom dia",
        "good afternoon": "boa tarde",
        "good evening": "boa noite",
        "good night": "boa noite",
        "customer service": "atendimento ao cliente",
        "customer support": "suporte ao cliente",
        "in progress": "em andamento",
        "out of stock": "esgotado",
        "credit card": "cartão de crédito",
        "debit card": "cartão de débito",
        "very good": "muito bom",
        "not working": "não está funcionando",
        "free shipping": "frete grátis"
    },
    "zh": {
        "thank you": "谢谢",
        "thanks a lot": "非常感谢",
        "good morning": "早上好",
        "good afternoon": "下午好",
        "good evening": "晚上好",
        "good night": "晚安",
        "customer service": "客户服务",
        "customer support": "客户支持",
        "in progress": "进行中",
        "out of stock": "缺货",
        "credit card": "信用卡",
        "very good": "非常好",
        "not working": "无法正常工作",
        "free shipping": "免运费"
    },
    "ja": {
        "thank you": "ありがとう",
        "thanks a lot": "どうもありがとうございます",
        "good morning": "おはようございます",
        "good afternoon": "こんにちは",
        "good evening": "こんばんは",
        "good night": "おやすみなさい",
        "customer service": "カスタマーサービス",
        "customer support": "カスタマーサポート",
        "in progress": "進行中",
        "out of stock": "在庫切れ",
        "credit card": "クレジットカード",
        "very good": "とても良い",
        "free shipping": "送料無料"
    },
    "ru": {
        "thank you": "спасибо",
        "thanks a lot": "большое спасибо",
        "good morning": "доброе утро",
        "good afternoon": "добрый день",
        "good evening": "добрый вечер",
        "good night": "спокойной ночи",
        "customer service": "обслуживание клиентов",
        "customer support": "служба поддержки",
        "in progress": "в процессе",
        "out of stock": "нет в наличии",
        "credit card": "кредитная карта",
        "very good": "очень хорошо",
        "free shipping": "бесплатная доставка"
    },
    "ar": {
        "thank you": "شكرا لك",
        "thanks a lot": "شكرا جزيلا",
        "good morning": "صباح الخير",
        "good evening": "مساء الخير",
        "customer service": "خدمة العملاء",
        "customer support": "دعم العملاء",
        "in progress": "قيد التنفيذ",
        "out of stock": "غير متوفر بالمخزون",
        "credit card": "بطاقة ائتمان",
        "very good": "جيد جدا",
        "free shipping": "شحن مجاني"
    },
    "hi": {
        "thank you": "धन्यवाद",
        "thanks a lot": "बहुत बहुत धन्यवाद",
        "good morning": "शुभ प्रभात",
        "good afternoon": "शुभ दोपहर",
        "good evening": "शुभ संध्या",
        "good night": "शुभ रात्रि",
        "customer service": "ग्राहक सेवा",
        "customer support": "ग्राहक सहायता",
        "in progress": "प्रगति पर है",
        "out of stock": "स्टॉक खत्म",
        "credit card": "क्रेडिट कार्ड",
        "very good": "बहुत अच्छा",
        "free shipping": "मुफ़्त डिलीवरी"
    }
}

# Core word translations across English to multiple target languages
WORD_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "es": {
        # Greetings & conversational
        "hello": "hola", "hi": "hola", "welcome": "bienvenido", "goodbye": "adiós",
        "bye": "adiós", "please": "por favor", "thanks": "gracias", "yes": "sí",
        "no": "no", "okay": "bien", "ok": "bien", "sure": "seguro",
        "sorry": "lo siento", "excuse": "disculpe", "pardon": "perdón",

        # Feedback & Sentiment
        "good": "bueno", "great": "genial", "excellent": "excelente", "amazing": "increíble",
        "wonderful": "maravilloso", "love": "amor", "loved": "amado", "awesome": "asombroso",
        "perfect": "perfecto", "bad": "malo", "poor": "pobre", "terrible": "terrible",
        "awful": "horrible", "horrible": "horrible", "worst": "peor", "hate": "odiar",
        "happy": "feliz", "unhappy": "infeliz", "satisfied": "satisfecho",
        "disappointed": "decepcionado", "problem": "problema", "problems": "problemas",
        "issue": "problema", "issues": "problemas", "error": "error", "errors": "errores",
        "bug": "error", "clean": "limpio", "dirty": "sucio", "broken": "roto",
        "fast": "rápido", "slow": "lento", "easy": "fácil", "hard": "difícil",
        "difficult": "difícil", "useful": "útil", "useless": "inútil", "helpful": "útil",
        "superb": "magnífico", "fantastic": "fantástico", "fine": "bien",

        # Business / E-commerce / Tech
        "customer": "cliente", "customers": "clientes", "client": "cliente", "user": "usuario",
        "users": "usuarios", "order": "pedido", "orders": "pedidos", "product": "producto",
        "products": "productos", "item": "artículo", "items": "artículos", "price": "precio",
        "cost": "costo", "money": "dinero", "free": "gratis", "discount": "descuento",
        "payment": "pago", "invoice": "factura", "receipt": "recibo", "account": "cuenta",
        "service": "servicio", "services": "servicios", "support": "soporte",
        "shipping": "envío", "delivery": "entrega", "return": "devolución", "returns": "devoluciones",
        "refund": "reembolso", "cancel": "cancelar", "cancelled": "cancelado",
        "success": "éxito", "failure": "fallo", "failed": "fallido", "status": "estado",
        "pending": "pendiente", "completed": "completado", "approved": "aprobado",
        "rejected": "rechazado", "verified": "verificado", "active": "activo",
        "inactive": "inactivo", "open": "abierto", "closed": "cerrado",
        "new": "nuevo", "old": "viejo", "updated": "actualizado", "created": "creado",
        "data": "datos", "dataset": "conjunto de datos", "report": "informe",
        "file": "archivo", "files": "archivos", "system": "sistema", "network": "red",
        "server": "servidor", "email": "correo electrónico", "phone": "teléfono",
        "message": "mensaje", "messages": "mensajes", "address": "dirección",
        "date": "fecha", "time": "tiempo", "year": "año", "month": "mes", "day": "día",
        "hour": "hora", "minute": "minuto", "second": "segundo", "name": "nombre",
        "title": "título", "description": "descripción", "category": "categoría",
        "review": "reseña", "reviews": "reseñas", "rating": "calificación",
        "feedback": "comentarios", "help": "ayuda", "info": "información",

        # Grammar & Common Connectors
        "and": "y", "or": "o", "but": "pero", "with": "con", "without": "sin",
        "for": "para", "from": "de", "to": "a", "in": "en", "on": "en",
        "at": "en", "by": "por", "about": "acerca de", "is": "es", "are": "son",
        "was": "era", "were": "eran", "have": "tener", "has": "tiene",
        "had": "tenía", "this": "este", "that": "ese", "these": "estos",
        "those": "esos", "the": "el", "a": "un", "an": "un", "all": "todo",
        "some": "algunos", "many": "muchos", "much": "mucho", "more": "más",
        "less": "menos", "very": "muy", "not": "no", "what": "qué",
        "where": "dónde", "when": "cuándo", "why": "por qué", "how": "cómo",
        "who": "quién", "which": "cuál", "we": "nosotros", "you": "usted",
        "they": "ellos", "i": "yo", "he": "él", "she": "ella", "it": "ello"
    },
    "fr": {
        "hello": "bonjour", "hi": "salut", "welcome": "bienvenue", "goodbye": "au revoir",
        "bye": "au revoir", "please": "s'il vous plaît", "thanks": "merci", "yes": "oui",
        "no": "non", "okay": "d'accord", "ok": "d'accord", "sure": "bien sûr",
        "sorry": "désolé", "excuse": "excusez-moi", "pardon": "pardon",
        "good": "bon", "great": "génial", "excellent": "excellent", "amazing": "incroyable",
        "wonderful": "merveilleux", "love": "amour", "loved": "aimé", "awesome": "fantastique",
        "perfect": "parfait", "bad": "mauvais", "poor": "médiocre", "terrible": "terrible",
        "awful": "affreux", "horrible": "horrible", "worst": "pire", "hate": "détester",
        "happy": "heureux", "unhappy": "malheureux", "satisfied": "satisfait",
        "disappointed": "déçu", "problem": "problème", "problems": "problèmes",
        "issue": "problème", "issues": "problèmes", "error": "erreur", "errors": "erreurs",
        "bug": "bogue", "clean": "propre", "dirty": "sale", "broken": "cassé",
        "fast": "rapide", "slow": "lent", "easy": "facile", "hard": "difficile",
        "difficult": "difficile", "useful": "utile", "useless": "inutile", "helpful": "utile",
        "customer": "client", "customers": "clients", "client": "client", "user": "utilisateur",
        "users": "utilisateurs", "order": "commande", "orders": "commandes", "product": "produit",
        "products": "produits", "item": "article", "items": "articles", "price": "prix",
        "cost": "coût", "money": "argent", "free": "gratuit", "discount": "réduction",
        "payment": "paiement", "invoice": "facture", "receipt": "reçu", "account": "compte",
        "service": "service", "services": "services", "support": "support",
        "shipping": "expédition", "delivery": "livraison", "return": "retour", "returns": "retours",
        "refund": "remboursement", "cancel": "annuler", "cancelled": "annulé",
        "success": "succès", "failure": "échec", "failed": "échoué", "status": "statut",
        "pending": "en attente", "completed": "terminé", "approved": "approuvé",
        "rejected": "rejeté", "verified": "vérifié", "active": "actif",
        "inactive": "inactif", "open": "ouvert", "closed": "fermé",
        "new": "nouveau", "old": "ancien", "updated": "mis à jour",
        "data": "données", "report": "rapport", "file": "fichier", "system": "système",
        "email": "e-mail", "phone": "téléphone", "message": "message", "address": "adresse",
        "date": "date", "time": "temps", "year": "année", "month": "mois", "day": "jour",
        "name": "nom", "title": "titre", "description": "description", "category": "catégorie",
        "review": "avis", "feedback": "retour", "help": "aide",
        "and": "et", "or": "ou", "but": "mais", "with": "avec", "without": "sans",
        "for": "pour", "from": "de", "to": "à", "in": "dans", "on": "sur",
        "is": "est", "are": "sont", "was": "était", "were": "étaient", "have": "avoir",
        "this": "ce", "that": "cela", "the": "le", "a": "un", "an": "un", "all": "tout",
        "very": "très", "not": "non", "what": "quoi", "where": "où", "when": "quand",
        "why": "pourquoi", "how": "comment", "who": "qui", "which": "lequel"
    },
    "de": {
        "hello": "hallo", "hi": "hallo", "welcome": "willkommen", "goodbye": "auf wiedersehen",
        "bye": "tschuess", "please": "bitte", "thanks": "danke", "yes": "ja",
        "no": "nein", "okay": "in ordnung", "ok": "ok", "sure": "sicher",
        "sorry": "entschuldigung",
        "good": "gut", "great": "grossartig", "excellent": "ausgezeichnet", "amazing": "erstaunlich",
        "wonderful": "wunderbar", "love": "liebe", "awesome": "klasse", "perfect": "perfekt",
        "bad": "schlecht", "poor": "mangelhaft", "terrible": "schrecklich", "awful": "furchtbar",
        "horrible": "entsetzlich", "worst": "schlechteste", "hate": "hassen",
        "happy": "gluecklich", "satisfied": "zufrieden", "disappointed": "enttaeuscht",
        "problem": "problem", "problems": "probleme", "issue": "problem", "issues": "probleme",
        "error": "fehler", "errors": "fehler", "bug": "fehler", "clean": "sauber",
        "dirty": "schmutzig", "broken": "kaputt", "fast": "schnell", "slow": "langsam",
        "easy": "einfach", "hard": "schwer", "difficult": "schwierig", "useful": "nuetzlich",
        "customer": "kunde", "customers": "kunden", "user": "benutzer", "users": "benutzer",
        "order": "bestellung", "orders": "bestellungen", "product": "produkt", "products": "produkte",
        "item": "artikel", "items": "artikel", "price": "preis", "cost": "kosten",
        "money": "geld", "free": "kostenlos", "discount": "rabatt", "payment": "zahlung",
        "invoice": "rechnung", "receipt": "quittung", "account": "konto", "service": "service",
        "support": "unterstuetzung", "shipping": "versand", "delivery": "lieferung",
        "return": "rueckgabe", "refund": "rueckerstattung", "cancel": "abbrechen",
        "success": "erfolg", "failure": "fehlschlag", "failed": "fehlgeschlagen",
        "status": "status", "pending": "ausstehend", "completed": "abgeschlossen",
        "approved": "genehmigt", "rejected": "abgelehnt", "verified": "verifiziert",
        "active": "aktiv", "inactive": "inaktiv", "open": "offen", "closed": "geschlossen",
        "new": "neu", "old": "alt", "updated": "aktualisiert",
        "data": "daten", "report": "bericht", "file": "datei", "system": "system",
        "email": "e-mail", "phone": "telefon", "message": "nachricht", "address": "adresse",
        "date": "datum", "time": "zeit", "year": "jahr", "month": "monat", "day": "tag",
        "name": "name", "title": "titel", "description": "beschreibung",
        "review": "bewertung", "feedback": "rueckmeldung", "help": "hilfe",
        "and": "und", "or": "oder", "but": "aber", "with": "mit", "without": "ohne",
        "for": "fuer", "from": "von", "to": "nach", "in": "in", "on": "auf",
        "is": "ist", "are": "sind", "was": "war", "were": "waren", "have": "haben",
        "the": "der", "a": "ein", "an": "ein", "all": "alle", "very": "sehr", "not": "nicht"
    },
    "it": {
        "hello": "ciao", "hi": "ciao", "welcome": "benvenuto", "goodbye": "arrivederci",
        "please": "per favore", "thanks": "grazie", "yes": "sì", "no": "no",
        "good": "buono", "great": "ottimo", "excellent": "eccellente", "amazing": "incredibile",
        "wonderful": "meraviglioso", "love": "amore", "perfect": "perfetto", "bad": "cattivo",
        "terrible": "terribile", "happy": "felice", "satisfied": "soddisfatto",
        "problem": "problema", "error": "errore", "broken": "rotto", "fast": "veloce",
        "slow": "lento", "easy": "facile", "customer": "cliente", "user": "utente",
        "order": "ordine", "product": "prodotto", "price": "prezzo", "free": "gratuito",
        "payment": "pagamento", "service": "servizio", "support": "supporto",
        "delivery": "consegna", "refund": "rimborso", "status": "stato",
        "completed": "completato", "active": "attivo", "data": "dati",
        "and": "e", "or": "o", "but": "ma", "with": "con", "is": "è", "the": "il", "a": "un"
    },
    "pt": {
        "hello": "olá", "hi": "oi", "welcome": "bem-vindo", "goodbye": "adeus",
        "please": "por favor", "thanks": "obrigado", "yes": "sim", "no": "não",
        "good": "bom", "great": "ótimo", "excellent": "excelente", "amazing": "incrível",
        "wonderful": "maravilhoso", "love": "amor", "perfect": "perfeito", "bad": "ruim",
        "terrible": "terrível", "happy": "feliz", "satisfied": "satisfeito",
        "problem": "problema", "error": "erro", "broken": "quebrado", "fast": "rápido",
        "slow": "lento", "easy": "fácil", "customer": "cliente", "user": "usuário",
        "order": "pedido", "product": "produto", "price": "preço", "free": "grátis",
        "payment": "pagamento", "service": "serviço", "support": "suporte",
        "delivery": "entrega", "refund": "reembolso", "status": "status",
        "completed": "concluído", "active": "ativo", "data": "dados",
        "and": "e", "or": "ou", "but": "mas", "with": "com", "is": "é", "the": "o", "a": "um"
    },
    "zh": {
        "hello": "你好", "hi": "嗨", "welcome": "欢迎", "goodbye": "再见",
        "please": "请", "thanks": "谢谢", "yes": "是", "no": "否",
        "good": "好", "great": "棒", "excellent": "优秀", "amazing": "太棒了",
        "wonderful": "极好", "love": "爱", "perfect": "完美", "bad": "不好",
        "terrible": "糟糕", "happy": "开心", "satisfied": "满意",
        "problem": "问题", "error": "错误", "broken": "损坏", "fast": "快速",
        "slow": "缓慢", "easy": "简单", "customer": "客户", "user": "用户",
        "order": "订单", "product": "产品", "price": "价格", "free": "免费",
        "payment": "支付", "service": "服务", "support": "支持",
        "delivery": "交付", "refund": "退款", "status": "状态",
        "completed": "已完成", "active": "活跃", "data": "数据",
        "and": "和", "or": "或", "but": "但是", "with": "与", "is": "是"
    },
    "ja": {
        "hello": "こんにちは", "hi": "やあ", "welcome": "ようこそ", "goodbye": "さようなら",
        "please": "お願いします", "thanks": "ありがとう", "yes": "はい", "no": "いいえ",
        "good": "良い", "great": "すばらしい", "excellent": "優れている", "amazing": "素晴らしい",
        "wonderful": "素敵", "love": "愛", "perfect": "完璧", "bad": "悪い",
        "terrible": "ひどい", "happy": "幸せ", "satisfied": "満足",
        "problem": "問題", "error": "エラー", "broken": "壊れた", "fast": "速い",
        "slow": "遅い", "easy": "簡単", "customer": "顧客", "user": "ユーザー",
        "order": "注文", "product": "製品", "price": "価格", "free": "無料",
        "payment": "支払い", "service": "サービス", "support": "サポート",
        "delivery": "配達", "refund": "返金", "status": "ステータス",
        "completed": "完了", "active": "アクティブ", "data": "データ",
        "and": "そして", "or": "または", "but": "しかし", "with": "と一緒に", "is": "です"
    },
    "ru": {
        "hello": "здравствуйте", "hi": "привет", "welcome": "добро пожаловать", "goodbye": "до свидания",
        "please": "пожалуйста", "thanks": "спасибо", "yes": "да", "no": "нет",
        "good": "хорошо", "great": "отлично", "excellent": "превосходно", "amazing": "удивительно",
        "wonderful": "замечательно", "love": "любовь", "perfect": "идеально", "bad": "плохо",
        "terrible": "ужасно", "happy": "счастлив", "satisfied": "доволен",
        "problem": "проблема", "error": "ошибка", "broken": "сломан", "fast": "быстро",
        "slow": "медленно", "easy": "легко", "customer": "клиент", "user": "пользователь",
        "order": "заказ", "product": "продукт", "price": "цена", "free": "бесплатно",
        "payment": "оплата", "service": "сервис", "support": "поддержка",
        "delivery": "доставка", "refund": "возврат", "status": "статус",
        "completed": "завершено", "active": "активен", "data": "данные",
        "and": "и", "or": "или", "but": "но", "with": "с", "is": "это"
    },
    "ar": {
        "hello": "مرحبا", "hi": "أهلا", "welcome": "أهلا بك", "goodbye": "مع السلامة",
        "please": "من فضلك", "thanks": "شكرا", "yes": "نعم", "no": "لا",
        "good": "جيد", "great": "عظيم", "excellent": "ممتاز", "amazing": "مدهش",
        "wonderful": "رائع", "love": "حب", "perfect": "مثالي", "bad": "سيء",
        "terrible": "فظيع", "happy": "سعيد", "satisfied": "راض",
        "problem": "مشكلة", "error": "خطأ", "broken": "مكسور", "fast": "سريع",
        "slow": "بطيء", "easy": "سهل", "customer": "عميل", "user": "مستخدم",
        "order": "طلب", "product": "منتج", "price": "سعر", "free": "مجاني",
        "payment": "دفع", "service": "خدمة", "support": "دعم",
        "delivery": "توصيل", "refund": "استرداد", "status": "حالة",
        "completed": "مكتمل", "active": "نشط", "data": "بيانات",
        "and": "و", "or": "أو", "but": "لكن", "with": "مع", "is": "هو"
    },
    "hi": {
        "hello": "नमस्ते", "hi": "नमस्ते", "welcome": "स्वागत है", "goodbye": "अलविदा",
        "please": "कृपया", "thanks": "धन्यवाद", "yes": "हाँ", "no": "नहीं",
        "good": "अच्छा", "great": "बहुत बढ़िया", "excellent": "उत्कृष्ट", "amazing": "अद्भुत",
        "wonderful": "शानदार", "love": "प्यार", "perfect": "उत्तम", "bad": "बुरा",
        "terrible": "भयानक", "happy": "खुश", "satisfied": "संतुष्ट",
        "problem": "समस्या", "error": "त्रुटि", "broken": "टूटा हुआ", "fast": "तेज़",
        "slow": "धीमा", "easy": "आसान", "customer": "ग्राहक", "user": "उपयोगकर्ता",
        "order": "आदेश", "product": "उत्पाद", "price": "मूल्य", "free": "मुफ़्त",
        "payment": "भुगतान", "service": "सेवा", "support": "सहायता",
        "delivery": "वितरण", "refund": "धनवापसी", "status": "स्थिति",
        "completed": "पूर्ण", "active": "सक्रिय", "data": "डेटा",
        "and": "और", "or": "या", "but": "लेकिन", "with": "साथ", "is": "है"
    }
}

# Supported language metadata
SUPPORTED_LANGUAGES: Dict[str, str] = {
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "zh": "Chinese",
    "ja": "Japanese",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "en": "English",
    "nl": "Dutch",
    "ko": "Korean",
    "tr": "Turkish"
}


def normalize_lang_code(lang: str) -> str:
    """Extract 2-character ISO language code from string like 'es', 'Spanish (es)', etc."""
    if not lang or not isinstance(lang, str):
        return "es"
    lang_clean = lang.strip().lower()
    match = re.search(r"\b([a-z]{2})\b", lang_clean)
    if match and match.group(1) in SUPPORTED_LANGUAGES:
        return match.group(1)
    if lang_clean in SUPPORTED_LANGUAGES:
        return lang_clean
    # Check language names
    for code, name in SUPPORTED_LANGUAGES.items():
        if name.lower() in lang_clean:
            return code
    return "es"


def translate_text_offline(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """
    Offline dictionary and rule-based translator.
    Preserves casing (UPPERCASE, Title Case, lowercase) and punctuation.
    """
    if not text or not isinstance(text, str):
        return "" if text is None else str(text)

    trimmed = text.strip()
    if not trimmed:
        return text

    target_lang = normalize_lang_code(target_lang)
    phrases = PHRASE_TRANSLATIONS.get(target_lang, {})
    lexicon = WORD_TRANSLATIONS.get(target_lang, {})

    if not lexicon and not phrases:
        # Fallback if unsupported target
        return f"[{target_lang.upper()}] {text}"

    # 1. Check exact full match in phrases or words
    text_lower = trimmed.lower()
    if text_lower in phrases:
        trans = phrases[text_lower]
        if trimmed.isupper():
            return trans.upper()
        if trimmed.istitle():
            return trans.title()
        return trans

    if text_lower in lexicon:
        trans = lexicon[text_lower]
        if trimmed.isupper():
            return trans.upper()
        if trimmed.istitle():
            return trans.title()
        return trans

    # 2. Multi-word phrase replacement in the string
    working_text = trimmed
    for phrase_src, phrase_tgt in phrases.items():
        pattern = re.compile(rf"\b{re.escape(phrase_src)}\b", re.IGNORECASE)
        def _phrase_replacer(match: re.Match) -> str:
            m_str = match.group(0)
            if m_str.isupper():
                return phrase_tgt.upper()
            if m_str.istitle():
                return phrase_tgt.title()
            return phrase_tgt
        working_text = pattern.sub(_phrase_replacer, working_text)

    # 3. Word-by-word token replacement preserving punctuation and casing
    tokens = re.split(r"(\w+)", working_text)
    translated_tokens = []
    for token in tokens:
        token_lower = token.lower()
        if token_lower in lexicon:
            trans = lexicon[token_lower]
            if token.isupper() and len(token) > 1:
                trans = trans.upper()
            elif token.istitle():
                trans = trans.title()
            translated_tokens.append(trans)
        else:
            translated_tokens.append(token)

    return "".join(translated_tokens)


_GOOGLE_TRANSLATE_ENDPOINT = "https://translate.googleapis.com/translate_a/single"
_GOOGLE_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0 Safari/537.36"
_MARKER_RE = re.compile(r"(?:^|\n)\s*@@\s*(\d+)\s*@@\s*")


def _request_google_translate(
    text: str,
    target_code: str,
    source_code: str,
    timeout: float = 8.0,
) -> Tuple[Optional[str], bool, Optional[str]]:
    """
    Sends a request to the public Google Translate endpoint (GET for standard payloads, POST for large ones).
    Returns (translated_text_or_None, retryable_rate_limit_or_transient, error_detail).
    """
    try:
        base_url = (
            f"{_GOOGLE_TRANSLATE_ENDPOINT}?"
            f"client=gtx&sl={urllib.parse.quote(source_code)}&tl={urllib.parse.quote(target_code)}&dt=t"
        )
        encoded_q = urllib.parse.quote(text)
        if len(base_url) + len(encoded_q) + 3 <= 3800:
            req = urllib.request.Request(
                f"{base_url}&q={encoded_q}",
                headers={"User-Agent": _GOOGLE_USER_AGENT},
            )
        else:
            body = urllib.parse.urlencode({"q": text}).encode("utf-8")
            req = urllib.request.Request(
                base_url,
                data=body,
                headers={
                    "User-Agent": _GOOGLE_USER_AGENT,
                    "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
                },
            )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status == 200:
                raw = response.read().decode("utf-8")
                data = json.loads(raw)
                if data and isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
                    segments = [seg[0] for seg in data[0] if seg and len(seg) > 0 and seg[0]]
                    if segments:
                        return "".join(segments), False, None
            return None, False, f"HTTP {response.status}: unexpected response payload"
    except urllib.error.HTTPError as e:
        retryable = e.code in (429, 500, 502, 503, 504)
        detail = f"HTTP {e.code}: {e.reason}"
        logger.debug(f"Online translation HTTP error ({detail})")
        return None, retryable, detail
    except Exception as e:
        detail = f"{type(e).__name__}: {e}"
        logger.debug(f"Online translation request failed ({detail}), transient failure.")
        return None, True, detail


def translate_text_online_google(text: str, target_lang: str, source_lang: str = "auto") -> Optional[str]:
    """
    Attempts public Google Translate endpoint with a short timeout.
    Returns None on network timeout/failure to trigger offline fallback.
    """
    if not text or not isinstance(text, str) or not text.strip():
        return text

    target_code = normalize_lang_code(target_lang)
    source_code = "auto" if source_lang in ["auto", "", None] else normalize_lang_code(source_lang)
    translated, _, _ = _request_google_translate(text, target_code, source_code, timeout=4.0)
    return translated


def _chunk_google_batches(
    texts: List[str],
    max_items: int = 25,
    max_chars: int = 1400,
) -> List[List[str]]:
    """Groups unique strings into bounded character/item batches for Google Translate POST requests."""
    batches: List[List[str]] = []
    solo_batches: List[List[str]] = []
    current: List[str] = []
    current_chars = 0

    for item in texts:
        # Strings containing the batch delimiter or exceeding max_chars go solo without delimiters.
        if "@@" in item or len(item) >= max_chars:
            solo_batches.append([item])
            continue

        item_cost = len(item) + 10
        if current and (len(current) >= max_items or current_chars + item_cost > max_chars):
            batches.append(current)
            current = []
            current_chars = 0

        current.append(item)
        current_chars += item_cost

    if current:
        batches.append(current)
    batches.extend(solo_batches)
    return batches


def _parse_batched_markers(joined: str, expected_count: int) -> Optional[List[str]]:
    """Extracts indexed translations from a delimiter-joined Google Translate response."""
    matches = list(_MARKER_RE.finditer(joined))
    if len(matches) != expected_count:
        return None

    results: List[str] = []
    for i, match in enumerate(matches):
        if int(match.group(1)) != i:
            return None
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(joined)
        results.append(joined[start:end].strip())
    return results


def _translate_google_batch(
    batch: List[str],
    target_code: str,
    source_code: str,
    max_retries: int = 2,
) -> Tuple[Dict[str, Optional[str]], bool, Optional[str]]:
    """
    Translates one batch via Google Translate. Splits misaligned batches recursively.
    Returns ({src: translated_or_None}, hit_rate_limit_or_transient_error, last_error).
    """
    if not batch:
        return {}, False, None

    if len(batch) == 1:
        item = batch[0]
        last_error: Optional[str] = None
        for attempt in range(max_retries + 1):
            translated, retryable, err_detail = _request_google_translate(item, target_code, source_code)
            if translated is not None:
                return {item: translated}, False, None
            last_error = err_detail or last_error
            if not retryable or attempt >= max_retries:
                return {item: None}, retryable, last_error
            time.sleep(0.75 * (2 ** attempt))
        return {item: None}, True, last_error

    payload = "\n".join(f"@@{i}@@ {item}" for i, item in enumerate(batch))
    joined: Optional[str] = None
    last_retryable = False
    last_error = None
    for attempt in range(max_retries + 1):
        joined, last_retryable, err_detail = _request_google_translate(payload, target_code, source_code)
        if joined is not None:
            break
        last_error = err_detail or last_error
        if not last_retryable or attempt >= max_retries:
            return {item: None for item in batch}, last_retryable, last_error
        time.sleep(0.75 * (2 ** attempt))

    if joined is None:
        return {item: None for item in batch}, last_retryable, last_error

    parsed = _parse_batched_markers(joined, len(batch))
    if parsed is not None:
        return {src: trans for src, trans in zip(batch, parsed)}, False, None

    # Marker mismatch: split in half so only conflicting segments fall back to smaller calls.
    mid = len(batch) // 2
    left_map, left_err, left_msg = _translate_google_batch(batch[:mid], target_code, source_code, max_retries=max_retries)
    right_map, right_err, right_msg = _translate_google_batch(batch[mid:], target_code, source_code, max_retries=max_retries)
    left_map.update(right_map)
    return left_map, (left_err or right_err), (left_msg or right_msg)


def _translate_unique_online_google(
    unique_texts: List[str],
    target_lang: str,
    source_lang: str = "auto",
    strict_online: bool = False,
    max_workers: int = 2,
) -> Tuple[Dict[str, Optional[str]], Dict[str, Any]]:
    """
    Translates deduplicated strings using paced batched requests and a circuit breaker.
    Prevents thousands of rows from blocking workers for hours or tripping anti-burst 429s.
    """
    target_code = normalize_lang_code(target_lang)
    source_code = "auto" if source_lang in ["auto", "", None] else normalize_lang_code(source_lang)

    batches = _chunk_google_batches(unique_texts)
    results: Dict[str, Optional[str]] = {}
    stats: Dict[str, Any] = {
        "unique_values": len(unique_texts),
        "batches_total": len(batches),
        "batches_completed": 0,
        "online_translated_values": 0,
        "offline_fallback_values": 0,
        "circuit_breaker_tripped": 0,
        "last_error": None,
    }
    if not batches:
        return results, stats

    breaker_lock = threading.Lock()
    consecutive_failures = 0
    breaker_open = False
    last_error: Optional[str] = None
    max_consecutive_failures = 5
    retries = 3 if strict_online else 1
    workers = min(max_workers, len(batches))

    def _run_batch(idx: int, batch: List[str]) -> Tuple[List[str], Dict[str, Optional[str]], bool]:
        nonlocal consecutive_failures, breaker_open, last_error
        with breaker_lock:
            if breaker_open:
                return batch, {item: None for item in batch}, True
        # Gentle stagger on initial batches avoids bursting cloud IPs into HTTP 429
        if idx > 0 and idx < workers:
            time.sleep(0.15 * idx)
        batch_map, hit_error, err_detail = _translate_google_batch(
            batch, target_code, source_code, max_retries=retries
        )
        with breaker_lock:
            if err_detail:
                last_error = err_detail
            if any(v is not None for v in batch_map.values()):
                consecutive_failures = 0
            elif hit_error:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    breaker_open = True
        return batch, batch_map, hit_error

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="GoogleTranslate") as pool:
        futures = [pool.submit(_run_batch, idx, batch) for idx, batch in enumerate(batches)]
        for fut in as_completed(futures):
            batch, batch_map, _ = fut.result()
            stats["batches_completed"] += 1
            for item in batch:
                val = batch_map.get(item)
                results[item] = val
                if val is not None:
                    stats["online_translated_values"] += 1
                else:
                    stats["offline_fallback_values"] += 1

    if breaker_open:
        stats["circuit_breaker_tripped"] = 1
    stats["last_error"] = last_error

    return results, stats


class TranslationRecipe(BaseRecipe):
    """
    NLP / Text Translation Recipe.
    Translates text columns into another language with zero-dependency offline dictionary
    lexicon and optional online engine fallback.
    """

    recipe_id = "text_translation"
    name = "Translation"
    version = "1.0.0"
    category = "nlp"
    description = "Translates text columns into another language."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    inputs = [
        RecipePort(
            id="dataframe",
            label="Input DataFrame",
            type="dataframe",
            required=True,
            max_connections=1,
            description="Dataset containing text columns to translate"
        )
    ]

    outputs = [
        RecipePort(
            id="dataframe",
            label="Translated DataFrame",
            type="dataframe",
            description="Dataset containing translated text column(s)"
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "columns": {
                    "type": "column",
                    "input_type": "column_select",
                    "title": "Target Text Columns",
                    "description": "Text columns to translate into another language. If left empty, all detected text/object columns will be translated."
                },
                "destination_language": {
                    "type": "select",
                    "input_type": "dropdown",
                    "title": "Target Language",
                    "enum": [
                        "Spanish (es)",
                        "French (fr)",
                        "German (de)",
                        "Italian (it)",
                        "Portuguese (pt)",
                        "Chinese (zh)",
                        "Japanese (ja)",
                        "Russian (ru)",
                        "Arabic (ar)",
                        "Hindi (hi)",
                        "English (en)",
                        "Dutch (nl)",
                        "Korean (ko)",
                        "Turkish (tr)"
                    ],
                    "default": "Spanish (es)",
                    "description": "Destination language for the translation."
                },
                "source_language": {
                    "type": "select",
                    "input_type": "dropdown",
                    "title": "Source Language",
                    "enum": [
                        "Auto-Detect (auto)",
                        "English (en)",
                        "Spanish (es)",
                        "French (fr)",
                        "German (de)",
                        "Italian (it)",
                        "Portuguese (pt)",
                        "Chinese (zh)",
                        "Japanese (ja)",
                        "Russian (ru)",
                        "Arabic (ar)",
                        "Hindi (hi)"
                    ],
                    "default": "Auto-Detect (auto)",
                    "description": "Source language code or 'auto' for automatic detection."
                },
                "engine": {
                    "type": "select",
                    "input_type": "dropdown",
                    "title": "Translation Engine",
                    "enum": [
                        "Offline Dictionary (Fast & Deterministic)",
                        "Google Translate (Public Web API with Offline Fallback)",
                        "Google Translate (Online Only - No Offline Fallback)",
                        "Mock / Simulation"
                    ],
                    "default": "Offline Dictionary (Fast & Deterministic)",
                    "description": "Choose translation engine. Offline dictionary requires zero internet connection or API keys."
                },
                "append_columns": {
                    "type": "boolean",
                    "input_type": "boolean",
                    "title": "Append Output Columns",
                    "default": True,
                    "description": "When true, appends new translated columns alongside existing columns. When false, replaces original text columns."
                },
                "output_suffix": {
                    "type": "text",
                    "input_type": "text",
                    "title": "Output Column Suffix",
                    "default": "_translated",
                    "description": "Suffix for newly appended translated columns (e.g. '_translated' or '_es')."
                }
            }
        }

    def execute(
        self,
        inputs: Dict[str, Any],
        config: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        df = inputs.get("dataframe")
        if df is None or not isinstance(df, pd.DataFrame):
            # Accept left_dataframe or input fallback
            df = inputs.get("left_dataframe") or inputs.get("input")
            if df is None or not isinstance(df, pd.DataFrame):
                return {
                    "dataframe": pd.DataFrame(),
                    "output_summary": {"error": "No valid input DataFrame provided for Text Translation."}
                }

        if df.empty:
            return {
                "dataframe": df.copy(),
                "metrics": {"total_rows": 0, "translated_columns": []},
                "output_summary": {"message": "Input DataFrame is empty. No translation performed."}
            }

        out_df = df.copy()

        # Parse configuration
        target_lang_raw = config.get("destination_language") or config.get("target_language") or "Spanish (es)"
        target_lang = normalize_lang_code(str(target_lang_raw))

        src_lang_raw = config.get("source_language", "Auto-Detect (auto)")
        source_lang = "auto" if "auto" in str(src_lang_raw).lower() else normalize_lang_code(str(src_lang_raw))

        engine_raw = str(config.get("engine", "Offline Dictionary")).lower()
        append_cols = bool(config.get("append_columns", True))
        suffix = str(config.get("output_suffix", "_translated")).strip() or "_translated"

        # Resolve target columns
        cols_cfg = config.get("columns")
        target_cols: List[str] = []
        if isinstance(cols_cfg, list) and cols_cfg:
            target_cols = [str(c) for c in cols_cfg if str(c) in out_df.columns]
        elif isinstance(cols_cfg, str) and cols_cfg in out_df.columns:
            target_cols = [cols_cfg]
        else:
            # Auto-detect text columns (object or string dtypes)
            for col in out_df.columns:
                dtype_str = str(out_df[col].dtype).lower()
                if dtype_str in ["object", "string"] or "str" in dtype_str:
                    target_cols.append(col)

        if not target_cols:
            return {
                "dataframe": out_df,
                "metrics": {"total_rows": len(out_df), "translated_columns": []},
                "output_summary": {
                    "title": "Translation",
                    "message": "No text or string columns detected to translate.",
                    "status": "SKIPPED"
                }
            }

        # Deduplicate all non-empty strings across target columns once before mapping
        unique_texts: List[str] = []
        seen_texts = set()
        for col in target_cols:
            for val in out_df[col].dropna():
                val_str = str(val)
                if val_str.strip() and val_str not in seen_texts:
                    seen_texts.add(val_str)
                    unique_texts.append(val_str)

        translation_cache: Dict[str, str] = {}
        google_stats: Optional[Dict[str, Any]] = None
        is_mock = "mock" in engine_raw
        is_google = "google" in engine_raw
        strict_online = is_google and (
            "online only" in engine_raw or "no offline" in engine_raw or "strict" in engine_raw
        )

        if is_mock:
            for val_str in unique_texts:
                translation_cache[val_str] = f"[{target_lang.upper()}] {val_str}"
        elif is_google:
            online_map, google_stats = _translate_unique_online_google(
                unique_texts,
                target_lang=target_lang,
                source_lang=source_lang,
                strict_online=strict_online,
            )
            failed_items = [s for s in unique_texts if online_map.get(s) is None]
            if strict_online and failed_items:
                detail = google_stats.get("last_error") or "rate limiting or network failure"
                raise RuntimeError(
                    f"Google Translate (Online Only) failed for {len(failed_items)} of {len(unique_texts)} "
                    f"unique values ({detail})."
                )
            for val_str in unique_texts:
                translated = online_map.get(val_str)
                if translated is None:
                    translated = translate_text_offline(val_str, target_lang, source_lang)
                translation_cache[val_str] = translated
        else:
            for val_str in unique_texts:
                translation_cache[val_str] = translate_text_offline(val_str, target_lang, source_lang)

        def _lookup_cached(val: Any) -> Any:
            if val is None or pd.isna(val):
                return val
            val_str = str(val)
            if not val_str.strip():
                return val_str
            return translation_cache.get(val_str, val_str)

        total_translations = 0
        column_summaries = {}

        for col in target_cols:
            series = out_df[col]
            translated_series = series.map(_lookup_cached)
            non_empty_count = translated_series.dropna().count()
            total_translations += int(non_empty_count)

            out_col_name = f"{col}{suffix}" if append_cols else col
            out_df[out_col_name] = translated_series

            sample_pairs = []
            for orig, trans in zip(series.head(3), translated_series.head(3)):
                if pd.notna(orig) and pd.notna(trans):
                    sample_pairs.append({"original": str(orig), "translated": str(trans)})

            column_summaries[col] = {
                "output_column": out_col_name,
                "translated_rows": int(non_empty_count),
                "samples": sample_pairs
            }

        lang_name = SUPPORTED_LANGUAGES.get(target_lang, target_lang.upper())
        engine_display = (
            "Mock Simulation" if is_mock
            else "Google Translate (Online Only)" if strict_online
            else "Google Translate (Public)" if is_google
            else "Offline Dictionary"
        )

        metrics: Dict[str, Any] = {
            "total_rows": len(out_df),
            "translated_columns": target_cols,
            "target_language": target_lang,
            "target_language_name": lang_name,
            "source_language": source_lang,
            "engine": engine_display,
            "unique_values": len(unique_texts),
            "total_translated_cells": total_translations,
            "column_breakdown": column_summaries
        }
        if google_stats is not None:
            metrics["online_translated_values"] = google_stats["online_translated_values"]
            metrics["offline_fallback_values"] = google_stats["offline_fallback_values"]
            metrics["batches_total"] = google_stats["batches_total"]
            metrics["circuit_breaker_tripped"] = bool(google_stats["circuit_breaker_tripped"])
            if google_stats.get("last_error"):
                metrics["last_error"] = google_stats["last_error"]

        output_summary = {
            "title": "Text Translation Completed",
            "message": f"Successfully translated {len(target_cols)} column(s) into {lang_name} ({target_lang}) across {len(out_df)} rows using {engine_display}.",
            "metrics": metrics,
            "status": "SUCCESS"
        }

        return {
            "dataframe": out_df,
            "metrics": metrics,
            "output_summary": output_summary
        }
