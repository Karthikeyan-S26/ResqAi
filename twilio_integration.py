"""
Twilio Phone Integration for RAPID-100 Emergency Call Center
Handles incoming phone calls to 8939533725 via Twilio webhooks.

Setup Instructions:
1. Create a Twilio account at https://www.twilio.com/
2. Get a Twilio phone number (8939533725 or similar)
3. Set environment variables:
   - TWILIO_ACCOUNT_SID
   - TWILIO_AUTH_TOKEN
   - TWILIO_PHONE_NUMBER
4. Configure webhook URL in Twilio Console:
   - Voice webhook: https://your-domain/twilio/voice
   - Status callback: https://your-domain/twilio/status
5. Use ngrok for local testing: ngrok http 5000
"""

import os
import logging
from datetime import datetime
from flask import request, Response
import tempfile
import requests

logger = logging.getLogger(__name__)

# Try to import Twilio
try:
    from twilio.twiml.voice_response import VoiceResponse, Gather
    from twilio.rest import Client
    TWILIO_AVAILABLE = True
except ImportError:
    TWILIO_AVAILABLE = False
    logger.warning("Twilio library not installed. Run: pip install twilio")

# Configuration
class TwilioConfig:
    ACCOUNT_SID = os.environ.get('TWILIO_ACCOUNT_SID', '')
    AUTH_TOKEN = os.environ.get('TWILIO_AUTH_TOKEN', '')
    PHONE_NUMBER = os.environ.get('TWILIO_PHONE_NUMBER', '+918939533725')
    
    # Recording settings
    MAX_RECORDING_LENGTH = 120  # seconds
    RECORDING_TIMEOUT = 3  # seconds of silence to stop
    
    # Messages
    GREETING_MESSAGE = (
        "You have reached the Rapid 100 Emergency Response Center. "
        "Please describe your emergency clearly after the beep. "
        "Speak slowly and include your location."
    )
    THANK_YOU_MESSAGE = (
        "Thank you. Your emergency has been received and is being processed. "
        "Help is on the way. Please stay calm and stay on the line if possible."
    )
    ERROR_MESSAGE = (
        "We are experiencing technical difficulties. "
        "Please call back or dial 911 for immediate assistance."
    )


class TwilioHandler:
    """Handles Twilio voice interactions for emergency calls."""
    
    def __init__(self, call_center_controller):
        self.call_center = call_center_controller
        self.client = None
        
        if TWILIO_AVAILABLE and TwilioConfig.ACCOUNT_SID and TwilioConfig.AUTH_TOKEN:
            try:
                self.client = Client(TwilioConfig.ACCOUNT_SID, TwilioConfig.AUTH_TOKEN)
                logger.info("✅ Twilio client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Twilio client: {e}")
    
    def handle_incoming_call(self):
        """
        Handle incoming voice call - returns TwiML response.
        Called when someone dials the emergency number.
        """
        if not TWILIO_AVAILABLE:
            return self._error_response("Twilio not available")
        
        response = VoiceResponse()
        
        # Get caller info
        caller_number = request.values.get('From', 'Unknown')
        call_sid = request.values.get('CallSid', '')
        
        logger.info(f"📞 Incoming call from {caller_number}, SID: {call_sid}")
        
        # Greet the caller
        response.say(TwilioConfig.GREETING_MESSAGE, voice='alice', language='en-US')
        
        # Record the emergency description
        response.record(
            action='/twilio/recording-complete',
            method='POST',
            max_length=TwilioConfig.MAX_RECORDING_LENGTH,
            timeout=TwilioConfig.RECORDING_TIMEOUT,
            transcribe=True,
            transcribe_callback='/twilio/transcription',
            play_beep=True,
            recording_status_callback='/twilio/recording-status'
        )
        
        # Fallback if recording fails
        response.say(TwilioConfig.ERROR_MESSAGE, voice='alice')
        
        return Response(str(response), mimetype='text/xml')
    
    def handle_recording_complete(self):
        """
        Handle completed recording - called after user stops speaking.
        """
        if not TWILIO_AVAILABLE:
            return self._error_response("Twilio not available")
        
        response = VoiceResponse()
        
        # Get recording info
        recording_url = request.values.get('RecordingUrl', '')
        recording_sid = request.values.get('RecordingSid', '')
        caller_number = request.values.get('From', 'Unknown')
        call_sid = request.values.get('CallSid', '')
        
        logger.info(f"📼 Recording complete: {recording_sid} from {caller_number}")
        
        if recording_url:
            # Download and process the recording asynchronously
            # For now, use Twilio's transcription service
            response.say(TwilioConfig.THANK_YOU_MESSAGE, voice='alice')
            
            # Store recording info for later processing
            self._store_pending_recording(
                call_sid=call_sid,
                recording_sid=recording_sid,
                recording_url=recording_url,
                caller_number=caller_number
            )
        else:
            response.say(TwilioConfig.ERROR_MESSAGE, voice='alice')
        
        response.hangup()
        
        return Response(str(response), mimetype='text/xml')
    
    def handle_transcription(self):
        """
        Handle Twilio transcription callback.
        This is called when Twilio finishes transcribing the recording.
        """
        transcription_text = request.values.get('TranscriptionText', '')
        recording_sid = request.values.get('RecordingSid', '')
        caller_number = request.values.get('From', 'Unknown')
        transcription_status = request.values.get('TranscriptionStatus', '')
        
        logger.info(f"📝 Transcription received for {recording_sid}: {transcription_status}")
        
        if transcription_status == 'completed' and transcription_text:
            # Process through call center
            try:
                result = self.call_center.process_incoming_call(
                    transcript=transcription_text,
                    caller_number=caller_number,
                    source='twilio_phone'
                )
                logger.info(f"✅ Phone call processed: {result.get('call_id')} - {result.get('category')}")
            except Exception as e:
                logger.error(f"Error processing transcription: {e}")
        
        return Response('OK', status=200)
    
    def handle_recording_status(self):
        """Handle recording status callbacks."""
        recording_status = request.values.get('RecordingStatus', '')
        recording_sid = request.values.get('RecordingSid', '')
        
        logger.info(f"📼 Recording status: {recording_sid} - {recording_status}")
        
        return Response('OK', status=200)
    
    def handle_call_status(self):
        """Handle call status callbacks."""
        call_status = request.values.get('CallStatus', '')
        call_sid = request.values.get('CallSid', '')
        caller_number = request.values.get('From', 'Unknown')
        
        logger.info(f"📞 Call status: {call_sid} from {caller_number} - {call_status}")
        
        return Response('OK', status=200)
    
    def download_and_process_recording(self, recording_url, caller_number):
        """
        Download recording from Twilio and process with Whisper.
        Falls back to this if Twilio transcription isn't used.
        """
        try:
            # Download recording (add .wav extension for format)
            audio_url = f"{recording_url}.wav"
            
            if self.client:
                # Use authenticated request for Twilio recordings
                response = requests.get(
                    audio_url,
                    auth=(TwilioConfig.ACCOUNT_SID, TwilioConfig.AUTH_TOKEN)
                )
            else:
                response = requests.get(audio_url)
            
            if response.status_code == 200:
                # Save to temp file
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                temp_path = os.path.join(tempfile.gettempdir(), f"twilio_call_{timestamp}.wav")
                
                with open(temp_path, 'wb') as f:
                    f.write(response.content)
                
                # Process through call center audio intake
                # This would need to be connected to the audio processor
                logger.info(f"Downloaded recording to {temp_path}")
                return temp_path
            else:
                logger.error(f"Failed to download recording: {response.status_code}")
                return None
                
        except Exception as e:
            logger.error(f"Error downloading recording: {e}")
            return None
    
    def _store_pending_recording(self, call_sid, recording_sid, recording_url, caller_number):
        """Store recording info for later processing if needed."""
        # This could be stored in database or cache for async processing
        logger.info(f"Stored pending recording: {recording_sid} for {caller_number}")
    
    def _error_response(self, message):
        """Generate error TwiML response."""
        if TWILIO_AVAILABLE:
            response = VoiceResponse()
            response.say(TwilioConfig.ERROR_MESSAGE, voice='alice')
            response.hangup()
            return Response(str(response), mimetype='text/xml')
        else:
            return Response("Twilio not available", status=503)
    
    def make_outbound_call(self, to_number, message):
        """Make an outbound call (for notifications)."""
        if not self.client:
            logger.error("Twilio client not initialized")
            return None
        
        try:
            call = self.client.calls.create(
                twiml=f'<Response><Say voice="alice">{message}</Say></Response>',
                to=to_number,
                from_=TwilioConfig.PHONE_NUMBER
            )
            logger.info(f"Outbound call initiated: {call.sid} to {to_number}")
            return call.sid
        except Exception as e:
            logger.error(f"Failed to make outbound call: {e}")
            return None


def register_twilio_routes(app, call_center_controller):
    """Register Twilio webhook routes with Flask app."""
    twilio_handler = TwilioHandler(call_center_controller)
    
    @app.route('/twilio/voice', methods=['POST'])
    def twilio_voice():
        """Webhook for incoming voice calls."""
        return twilio_handler.handle_incoming_call()
    
    @app.route('/twilio/recording-complete', methods=['POST'])
    def twilio_recording_complete():
        """Webhook for recording completion."""
        return twilio_handler.handle_recording_complete()
    
    @app.route('/twilio/transcription', methods=['POST'])
    def twilio_transcription():
        """Webhook for transcription results."""
        return twilio_handler.handle_transcription()
    
    @app.route('/twilio/recording-status', methods=['POST'])
    def twilio_recording_status():
        """Webhook for recording status updates."""
        return twilio_handler.handle_recording_status()
    
    @app.route('/twilio/status', methods=['POST'])
    def twilio_call_status():
        """Webhook for call status updates."""
        return twilio_handler.handle_call_status()
    
    @app.route('/twilio/test', methods=['GET'])
    def twilio_test():
        """Test endpoint to verify Twilio setup."""
        return {
            "twilio_available": TWILIO_AVAILABLE,
            "configured": bool(TwilioConfig.ACCOUNT_SID and TwilioConfig.AUTH_TOKEN),
            "phone_number": TwilioConfig.PHONE_NUMBER,
            "webhooks": {
                "voice": "/twilio/voice",
                "recording_complete": "/twilio/recording-complete",
                "transcription": "/twilio/transcription",
                "status": "/twilio/status"
            },
            "instructions": "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN in environment variables"
        }
    
    logger.info("📞 Twilio webhook routes registered")
    return twilio_handler
