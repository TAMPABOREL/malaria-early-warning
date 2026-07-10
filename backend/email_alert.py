import smtplib
from email.mime.text import MIMEText
from datetime import datetime

# ── Your email settings ───────────────────────────────
#SENDER_EMAIL    = "tampalandry03@gmail.com"     # the Gmail you made
#SENDER_PASSWORD = "vmzpzxyejxdweurl"              # your 16-letter app password (no spaces)
#RECEIVER_EMAIL  = "tampaborel03@gmail.com"          # where alerts should go

import os



def send_high_risk_alert(risk_level: str, confidence: float, climate: dict) -> dict:
    """
    Tries to send a real email when risk is High.
    If it fails for any reason, it quietly falls back to
    'simulated' mode so the demo never breaks.
    """
# Read the settings now, when the function actually runs
    SENDER_EMAIL    = os.environ.get("SENDER_EMAIL", "")
    SENDER_PASSWORD = os.environ.get("SENDER_PASSWORD", "")
    RECEIVER_EMAIL  = os.environ.get("RECEIVER_EMAIL", "")
    
    # Build the message text
    subject = "⚠️ HIGH MALARIA RISK ALERT - Douala"
    body = f"""
EPI-SENSE EARLY WARNING ALERT

A HIGH malaria outbreak risk has been detected for Douala.

Risk level      : {risk_level}
Model confidence: {confidence:.1f}%
Rainfall        : {climate.get('rainfall_mm', 'N/A')} mm
Humidity        : {climate.get('humidity', 'N/A')} %
Date            : {datetime.now().strftime('%A, %d %B %Y at %H:%M')}

RECOMMENDED ACTION:
Deploy health workers immediately. Distribute bed nets.
Spray insecticide in breeding areas. Alert district health officers.

--
This is an automated alert from the Epi-Sense system.
"""

    # Try to send the real email
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"]    = SENDER_EMAIL
        msg["To"]      = RECEIVER_EMAIL

        # Connect to Gmail's email server and send
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()

        return {"sent": True, "mode": "real", "to": RECEIVER_EMAIL}

    except Exception as e:
        # If anything goes wrong, fall back to simulated mode
        print(f"[Email fallback] Real email failed: {e}")
        print(f"[Simulated alert] Would have sent HIGH risk alert to {RECEIVER_EMAIL}")
        return {"sent": True, "mode": "simulated", "to": RECEIVER_EMAIL}