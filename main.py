# YouTube Transcript to Voice Training Dataset Processor

import re
import librosa
import soundfile as sf
import os
import pandas as pd
from pathlib import Path
import numpy as np

class YouTubeTranscriptProcessor:
    def __init__(self, audio_file, transcript_text, output_dir):
        """
        Process YouTube transcript with timestamps into training dataset
        
        Args:
            audio_file: Path to the full audio file
            transcript_text: Raw transcript text with timestamps
            output_dir: Directory to save processed dataset
        """
        self.audio_file = audio_file
        self.transcript_text = transcript_text
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        (self.output_dir / "wavs").mkdir(exist_ok=True)
        
    def parse_transcript(self):
        """Parse YouTube transcript format into structured data"""
        lines = self.transcript_text.strip().split('\n')
        segments = []
        current_timestamp = None
        current_text = []
        
        for line in lines:
            line = line.strip()
            
            # Check if line contains timestamp (format: MM:SS or HH:MM:SS)
            timestamp_match = re.match(r'^(\d{1,2}):(\d{2})(?::(\d{2}))?$', line)
            
            if timestamp_match:
                # Save previous segment if exists
                if current_timestamp is not None and current_text:
                    segments.append({
                        'start_time': current_timestamp,
                        'text': ' '.join(current_text).strip(),
                        'end_time': None  # Will be filled later
                    })
                
                # Parse new timestamp
                hours = 0
                minutes = int(timestamp_match.group(1))
                seconds = int(timestamp_match.group(2))
                
                # Handle HH:MM:SS format
                if timestamp_match.group(3):
                    hours = minutes
                    minutes = seconds
                    seconds = int(timestamp_match.group(3))
                
                current_timestamp = hours * 3600 + minutes * 60 + seconds
                current_text = []
                
            else:
                # This is transcript text
                if line and current_timestamp is not None:
                    # Clean the text
                    cleaned_text = self.clean_text(line)
                    if cleaned_text:
                        current_text.append(cleaned_text)
        
        # Don't forget the last segment
        if current_timestamp is not None and current_text:
            segments.append({
                'start_time': current_timestamp,
                'text': ' '.join(current_text).strip(),
                'end_time': None
            })
        
        # Calculate end times (start of next segment)
        for i in range(len(segments) - 1):
            segments[i]['end_time'] = segments[i + 1]['start_time']
        
        # For the last segment, estimate duration based on text length
        if segments:
            last_segment = segments[-1]
            estimated_duration = len(last_segment['text'].split()) * 0.6  # ~0.6 seconds per word
            last_segment['end_time'] = last_segment['start_time'] + max(2.0, estimated_duration)
        
        return segments
    
    def clean_text(self, text):
        """Clean transcript text for training"""
        # Remove markdown formatting
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        
        # Remove filler words and false starts (optional)
        # text = re.sub(r'\b(um|uh|like|you know)\b', '', text, flags=re.IGNORECASE)
        
        # Clean up multiple spaces
        text = ' '.join(text.split())
        
        # Remove empty parentheses, brackets
        text = re.sub(r'\(\s*\)', '', text)
        text = re.sub(r'\[\s*\]', '', text)
        
        return text.strip()
    
    def detect_language(self, text):
        """Simple language detection (you can improve this)"""
        # Count Korean characters
        korean_chars = len(re.findall(r'[가-힣]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        
        if korean_chars > english_chars:
            return 'ko'
        elif english_chars > 0:
            return 'en'
        else:
            return 'en'  # Default
    
    def extract_audio_segments(self, segments, min_duration=1.0, max_duration=10.0):
        """Extract audio segments based on timestamps"""
        print("Loading audio file...")
        audio, sr = librosa.load(self.audio_file, sr=22050)
        
        processed_segments = []
        
        for i, segment in enumerate(segments):
            start_time = segment['start_time']
            end_time = segment['end_time']
            duration = end_time - start_time
            
            # Skip segments that are too short or too long
            if not (min_duration <= duration <= max_duration):
                continue
            
            # Skip segments with very short text
            if len(segment['text'].split()) < 3:
                continue
            
            # Extract audio segment
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)
            
            if end_sample <= len(audio):
                audio_segment = audio[start_sample:end_sample]
                
                # Check audio quality (not too quiet)
                if np.max(np.abs(audio_segment)) > 0.01:
                    filename = f"segment_{i:04d}.wav"
                    filepath = self.output_dir / "wavs" / filename
                    
                    # Save audio
                    sf.write(filepath, audio_segment, sr)
                    
                    # Detect language
                    language = self.detect_language(segment['text'])
                    
                    processed_segments.append({
                        'filename': filename.replace('.wav', ''),
                        'language': language,
                        'text': segment['text'],
                        'duration': duration,
                        'start_time': start_time,
                        'end_time': end_time
                    })
        
        return processed_segments
    
    def create_metadata_file(self, segments):
        """Create metadata.csv for Coqui TTS training"""
        metadata_path = self.output_dir / "metadata.csv"
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            for segment in segments:
                # Format: filename|language|text (for multilingual)
                f.write(f"{segment['filename']}|{segment['language']}|{segment['text']}\n")
        
        print(f"Created metadata.csv with {len(segments)} segments")
        
        if len(segments) == 0:
            print("\nDataset Summary:")
            print("No valid segments were processed")
            return metadata_path
        
        # Create summary
        df = pd.DataFrame(segments)
        print(f"\nDataset Summary:")
        print(f"Total segments: {len(segments)}")
        print(f"Total duration: {df['duration'].sum():.2f} seconds ({df['duration'].sum()/60:.2f} minutes)")
        print(f"Languages: {df['language'].value_counts().to_dict()}")
        print(f"Average segment length: {df['duration'].mean():.2f} seconds")
        
        return metadata_path
    
    def process_full_transcript(self):
        """Main method to process everything"""
        print("Step 1: Parsing transcript...")
        segments = self.parse_transcript()
        print(f"Found {len(segments)} timestamp segments")
        
        print("\nStep 2: Extracting audio segments...")
        processed_segments = self.extract_audio_segments(segments)
        print(f"Processed {len(processed_segments)} valid audio segments")
        
        print("\nStep 3: Creating metadata file...")
        metadata_path = self.create_metadata_file(processed_segments)
        
        print(f"\nDone! Dataset ready at: {self.output_dir}")
        return processed_segments

# Usage Example
def main():
    # Your transcript text (paste the full thing here)
    transcript = """
        0:09
        Hello.
        0:20
        Hi
        0:30
        How are we all?
        0:40
        I'm good, thank you. Who am I?
        0:49
        I don't know? Guess.
        1:03
        Everyone thinks I'm Dani. I'm not Dani though.
        1:14
        Good evening~
        1:21
        You guys think I'm Dani? Do I sound like Dani today?
        1:27
        'Start talking, girl.' Sorry, I'll just... Okay, out of nowhere, I think I realized why...
        1:36
        I feel a bit awkward doing Instagram lives. It's because..
        1:43
        I feel like because anyone can watch it. And just having that in my brain makes me a bit nervous.
        1:50
        If you know what I mean. I'm like... I'm still not used to..
        1:55
        doing Instagram lives. Like... The fact anyone can watch me...
        2:04
        It's a bit... a bit...
        2:09
        What should I say? It's a bit...
        2:15
        Ummm... I'm a little shy— Like I'm timid—
        2:22
        Ah, I don't know. I don't think I'm used to it yet.
        2:28
        Yes, I'm shy. Anyway.. This is weird. Does like..
        2:34
        Does like everyone... Okay, maybe I should turn my camera on because I haven't done a live with my face yet.
        2:42
        But I don't... Give me a second. Let me just find this place where...
        2:47
        My room's a bit of a mess.
        3:07
        I don't know where to do it.
        3:18
        Let's find like an empty wall. Because I think that's the best option.
        3:40
        All right. I found an empty... I'm nervous.
        3:54
        Wait a minute. It's a little low.
        4:21
        I'm sorry! Okay. I'm not used to this. This is weird. I've never...
        4:33
        This is weird. Hi! I guess this is my first...
        4:39
        legit Instagram live. I guess? Right?
        4:46
        It's my first live. I was the only one who didn't show my face.
        4:52
        Yes, I'll own up to that.
        4:58
        I was the only one who didn’t show my face. Wait, being alone... Like.. Doing a live alone.. I don't know.
        5:08
        I need something with me.
        5:23
        Hello, I'm back. Okay. 'You improved my day' Awwwww~
        5:31
        My honor. What's that? I'm sorry. Recently...
        5:37
        Recently, like.. My languages have been all mixed up real real bad
        5:43
        Like, I can't even... It's really bad. Like, when I speak... It like, gets all caught up in my mouth.
        5:49
        The camera is still really low.
        6:02
        What do I have to balance on top of?
        6:09
        Please wait. Oh my god, this is like... I'm doing Tetris right now.
        6:18
        Okay, I think this should be fine.
        6:24
        Okay, this is.. this is.. this is not a bad setup.
        6:29
        'You look like a baby.' Thank you, I guess?
        6:35
        I guess? Thanks? Okay, I brought this friend today.
        6:41
        I was gonna bring my unicorn! I was going to bring it, but.. That one's a bit...
        6:47
        It has a bad case of being the center of attention I brought another friend.
        6:52
        Some of you probably seen him before. And there could be some of you who haven't seen him yet.
        7:00
        Yeah, I'm forever a baby. I was going to say it, but I didn't say it, so..
        7:05
        Look how cute he is. It's the Sun, by the way. As you can see, it's not in the sky right now
        7:12
        because he's right in my hands, so.. Stitch? I have put Stitch in storage.
        7:21
        Because my... my boy is a bit um... I have a bit... I have too... I had too many teddies.
        7:27
        Like plushies. So... I went through... Why does my voice sound weird?
        7:35
        I don't know why my voice sounds like, different to me. It's just probably to me. But I had too many teddies. So I kind of like...
        7:43
        Might cut through them. I like... I've limited my amount of teddies, so...
        7:51
        Right now on my bed I have the Sun, I have my unicorn and...
        7:56
        I have my pup. My um... my Schnauzer
        8:01
        plush. It's a bit howling?
        8:07
        Sorry guys, I don't know. I'm not an audio person, so I don't know how to do audio stuff.
        8:16
        'Congratulations for your new update, group!' Thank you! Thank you very much!
        8:27
        You know, originally, I was going to do voice, but I... I was only going to do a voice live.
        8:35
        But today...
        8:42
        No... I did it! I did it with the members last time.
        8:48
        'Hanni, cheer up!' Thank you. I'll do my best.
        8:55
        Originally, really, our...
        9:00
        BNZ. Our BNZs. (short for Bunniez) Only they were able to see it, but now the whole world...
        9:08
        I feel like I'm doing it in front of the entire world. I'm still not good at it.
        9:22
        Hanni's 'Ohnochu'? (Ohnochu: short for 'Today's song recommendation') What is 'Ohnochu'?
        9:34
        BNZ sounds good, right? There were a lot of.... witty Bunnies out there so...
        9:41
        someone suggested BNZ. From now on... From now on... Okay, nickname. It's a nickname.
        9:48
        BNZ, BNZee~ Wait what was 'Ohnochu'?
        10:08
        Please tell me what it is guys What is it? 'Ohnochu'?
        10:24
        There's no one to explain :(
        10:33
        There are a lot of comments— Oh! You saw that, right? My eye was twitching
        10:40
        I think the comments are coming out a little slow on Instagram.
        10:51
        Today's song recommendation! (The meaning of Ohnochu) I see~
        10:56
        Well, today... So it means 'Today's song recommendation'...
        11:03
        Okay. I guess the comments are a bit delayed.
        11:08
        However.. Is it that a big of a deal? Nuh uh.
        11:19
        'What blind boxes are you collecting?' I don't really collect blind boxes. I just buy the one that I think looks cute
        11:26
        When I see it, and then I just buy it. But recently...
        11:32
        I bought one with Snoopy. Let me go get it.
        11:41
        Oh, that's a bit...
        11:46
        Where did I put it? I put it somewhere.
        11:53
        Wait, I don't know where I put it.
        11:59
        Guys, I don't know where I put it. I'm so sorry. I'm not lying to you. I swear I bought...
        12:06
        A Snoopy blind box the other day. Not the other day, the other week.
        12:22
        I can't find it. I can't find it, but instead I will show you my dog-birds.
        12:30
        Let me show you my dog-birds. I haven't found a... They posted it on Instagram.
        12:41
        It's so cute. Hold on.
        12:46
        Actually, I was gonna go to bed early today but... You stole the Snoopy?
        12:54
        No wonder I can find it. Anyways. What was I saying just now?
        13:05
        I forgot. Anyways.
        13:13
        Okay. It's... it's.. um...
        13:20
        It's.. it's... dog-birds. (Brand Name: 개새 in Korean, literally dog figures with bird feet) So we have one that looks like Millie. (One of her dogs)
        13:30
        I looks like Millie, right? Millie... We got a... We have um... I think it's a corgi.
        13:36
        Corgi... Corgi...
        13:41
        We have... I think a beagle? A beagle?
        13:47
        A beagle. Then we have...
        13:55
        I don't know what this dog... I forgot what the name of this dog breed is.
        14:01
        What kind of dog is it? I forgot. AH! Dober...
        14:10
        Let me think for a second. It was like dobe or something like...
        14:19
        Dober... It starts with— Ah doberman! There you go. Thank you. Thank you very much.
        14:26
        It's a Doberman. How do you say a Doberman? My languages are just up in the air at the moment. Anyways...
        14:34
        This is a Doberman. A French bulldog!
        14:41
        It's like a French bulldog. Isn't it so cute?
        14:46
        And... I think it's a poodle?
        14:55
        Anyway, these are my dog-bird friends... But I still don't know where to put them in my room yet.
        15:04
        I thought about, but I don't know. I just can't imagine a place for them in my room.
        15:10
        So they're just living in a box. It's a box from my uncle.
        15:19
        I'm using it well. But I think she really looks like Millie.
        15:24
        She really looks like Millie. It's Millie, guys.
        15:32
        It's Millie. Anyways, I'm going to put them back in the box. They're living really well in the box.
        15:40
        So that's my um.. dog-bird collection. And um..
        15:45
        Thank you for listening to my TED talk.
        15:51
        'Where did... you find these? They're so cute.' I got gifted them.
        15:59
        Feet? Feet?
        16:23
        'I feel like I'm looking at Hanni from a long time ago.' What does that mean? From a long time ago?
        16:30
        From a long time ago? When I first debuted?
        16:36
        I didn't change.
        16:42
        Which one do you like the most? For me... For me...
        16:50
        Today my dog-birds... I didn't know I'd be introducing them.
        16:55
        Which one is my favorite? Actually, the one that looks like Millie kind of looks too much like Millie.
        17:01
        Because of that... I like it, but just by looking at it...
        17:16
        I think I like this one though— No, I like the corgi because the corgi's belly is really round.
        17:22
        I like the corgi. Yeah, look how round he looks. The French bulldog is also cute as well.
        17:40
        'LOL We all understand the Pham language.'
        17:46
        Did I make a mistake earlier?
        18:00
        Can you speak Spanish? No. No, I can't. In the past, I sang...
        18:07
        Remember Me? With Minnie sunbaenim. We sang that together. Back then.. I actually don't know Spanish so..
        18:14
        I practiced as hard as I could. I practiced my pronunciation a lot, but...
    """
    
    # Initialize processor
    processor = YouTubeTranscriptProcessor(
        audio_file="content/video_source.mp3",  # Your downloaded YouTube audio
        transcript_text=transcript,
        output_dir="content/voice_dataset"
    )
    
    # Process everything
    segments = processor.process_full_transcript()
    
    return segments

# For Google Colab usage:
# 1. Upload your audio file and transcript
# 2. Run this script
# 3. Manual review and language correction

def manual_language_correction(metadata_path):
    """Helper function to manually correct language tags"""
    df = pd.read_csv(metadata_path, names=['filename', 'language', 'text'], sep='|')
    
    print("Review and correct language tags:")
    for idx, row in df.iterrows():
        print(f"\n{idx}: {row['text']}")
        print(f"Current language: {row['language']}")
        new_lang = input("Correct language (en/ko/skip): ").strip().lower()
        
        if new_lang in ['en', 'ko']:
            df.at[idx, 'language'] = new_lang
    
    # Save corrected metadata
    df.to_csv(metadata_path, sep='|', header=False, index=False)
    print("Language corrections saved!")

# Advanced: Automatic sentence-level splitting
def split_long_segments(segments, max_length=8.0):
    """Split segments that are too long into sentence-level chunks"""
    import re
    
    refined_segments = []
    
    for segment in segments:
        duration = segment['duration']
        text = segment['text']
        
        if duration > max_length:
            # Split by sentences
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if len(sentences) > 1:
                # Estimate time per sentence
                time_per_sentence = duration / len(sentences)
                
                for i, sentence in enumerate(sentences):
                    if len(sentence.split()) >= 3:  # At least 3 words
                        new_segment = segment.copy()
                        new_segment['text'] = sentence
                        new_segment['duration'] = time_per_sentence
                        new_segment['filename'] = f"{segment['filename']}_sub{i}"
                        refined_segments.append(new_segment)
            else:
                refined_segments.append(segment)
        else:
            refined_segments.append(segment)
    
    return refined_segments

if __name__ == "__main__":
    segments = main()