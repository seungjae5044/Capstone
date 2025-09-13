"""
LLM-based sentence evaluation using Korean-Bllossom model
Evaluates sentences for topic relevance and novelty
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'shared'))

import time
import json
import threading
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque
import re

# For CoreML inference (placeholder - actual implementation depends on CoreML setup)
try:
    import coremltools as ct
    import numpy as np
    COREML_AVAILABLE = True
except ImportError:
    COREML_AVAILABLE = False
    print("CoreML not available, using mock evaluation")

from redis_communication import RedisCommunicationManager, MessageType

class LLMEvaluator:
    def __init__(self, comm_manager: RedisCommunicationManager):
        self.comm_manager = comm_manager
        self.model = None
        self.meeting_topic = ""
        self.conversation_history = deque(maxlen=50)  # Keep last 50 sentences for novelty check
        self.participant_stats = defaultdict(lambda: {
            'sentences': [],
            'topic_scores': [],
            'novelty_scores': [],
            'total_words': 0
        })
        self.total_sentences = 0
        self.is_running = False
        
        # English prompts for better model performance
        self.topic_relevance_prompt = """
        Evaluate how relevant the following sentence is to the meeting topic on a scale of 1-10.
        Meeting Topic: {topic}
        Sentence: "{sentence}"
        
        Consider:
        - Direct relationship to the topic (10 points)
        - Indirect but meaningful connection (6-8 points)  
        - Minimal connection (3-5 points)
        - No clear connection (1-2 points)
        
        Respond with only a number from 1 to 10.
        """
        
        self.novelty_prompt = """
        Evaluate how novel/new the following sentence is compared to previous conversation on a scale of 1-10.
        Current Sentence: "{sentence}"
        Previous Context: {context}
        
        Consider:
        - Completely new information or perspective (9-10 points)
        - New details on discussed topic (7-8 points)
        - Some new elements (5-6 points)
        - Minor variation of previous content (3-4 points)
        - Repetitive or redundant (1-2 points)
        
        Respond with only a number from 1 to 10.
        """
    
    def initialize_model(self):
        """Initialize the Korean-Bllossom CoreML model"""
        try:
            if COREML_AVAILABLE:
                # Placeholder for actual CoreML model loading
                # self.model = ct.models.MLModel('path/to/korean_bllossom_coreml_model')
                print("CoreML model would be loaded here")
                print("Using mock evaluation for now")
            else:
                print("CoreML not available, using mock evaluation")
            
            self.is_running = True
            return True
        except Exception as e:
            print(f"Error initializing LLM model: {e}")
            return False
    
    def evaluate_sentence_mock(self, sentence: str, prompt_type: str) -> int:
        """Mock evaluation function - replace with actual CoreML inference"""
        # Simple heuristic for demonstration
        if prompt_type == "topic":
            # Mock topic relevance based on keyword matching
            topic_words = self.meeting_topic.lower().split()
            sentence_words = sentence.lower().split()
            overlap = len(set(topic_words) & set(sentence_words))
            score = min(10, max(1, overlap * 2 + 4))
        else:  # novelty
            # Mock novelty based on similarity to recent sentences
            recent_text = " ".join([s for s, _ in list(self.conversation_history)[-5:]])
            if sentence.lower() in recent_text.lower():
                score = 2  # Very similar
            elif any(word in recent_text.lower() for word in sentence.lower().split() if len(word) > 3):
                score = 5  # Some overlap
            else:
                score = 8  # Relatively novel
        
        return score
    
    def evaluate_sentence_coreml(self, sentence: str, prompt: str) -> int:
        """Evaluate sentence using CoreML model"""
        try:
            if self.model is None:
                return self.evaluate_sentence_mock(sentence, "mock")
            
            # Prepare input for CoreML model
            input_text = prompt.format(sentence=sentence)
            
            # This is a placeholder - actual implementation depends on model format
            # prediction = self.model.predict({'input_text': input_text})
            # score = self.extract_score_from_response(prediction['output'])
            
            # For now, use mock evaluation
            return self.evaluate_sentence_mock(sentence, "mock")
            
        except Exception as e:
            print(f"Error in CoreML evaluation: {e}")
            return self.evaluate_sentence_mock(sentence, "mock")
    
    def extract_score_from_response(self, response: str) -> int:
        """Extract numeric score from model response"""
        try:
            # Look for numbers in the response
            numbers = re.findall(r'\b([1-9]|10)\b', str(response))
            if numbers:
                score = int(numbers[0])
                return max(1, min(10, score))
        except:
            pass
        return 5  # Default score if extraction fails
    
    def evaluate_topic_relevance(self, sentence: str) -> int:
        """Evaluate topic relevance of a sentence"""
        prompt = self.topic_relevance_prompt.format(
            topic=self.meeting_topic,
            sentence=sentence
        )
        return self.evaluate_sentence_coreml(sentence, prompt)
    
    def evaluate_novelty(self, sentence: str) -> int:
        """Evaluate novelty of a sentence"""
        # Prepare context from recent conversation
        context_sentences = [s for s, _ in list(self.conversation_history)[-10:]]
        context = " | ".join(context_sentences) if context_sentences else "No previous context"
        
        prompt = self.novelty_prompt.format(
            sentence=sentence,
            context=context
        )
        return self.evaluate_sentence_coreml(sentence, prompt)
    
    def process_transcription(self, message_data: Dict):
        """Process incoming transcription and evaluate"""
        text = message_data['text']
        speaker_id = message_data['speaker_id']
        timestamp = message_data['timestamp']
        
        # Evaluate the sentence
        topic_score = self.evaluate_topic_relevance(text)
        novelty_score = self.evaluate_novelty(text)
        
        # Update statistics
        self.participant_stats[speaker_id]['sentences'].append({
            'text': text,
            'timestamp': timestamp,
            'topic_score': topic_score,
            'novelty_score': novelty_score
        })
        self.participant_stats[speaker_id]['topic_scores'].append(topic_score)
        self.participant_stats[speaker_id]['novelty_scores'].append(novelty_score)
        self.participant_stats[speaker_id]['total_words'] += len(text.split())
        
        # Add to conversation history
        self.conversation_history.append((text, speaker_id))
        self.total_sentences += 1
        
        # Calculate current averages and contribution
        scores = self.calculate_current_scores()
        
        # Send evaluation results to interface
        self.comm_manager.send_message(
            'evaluation',
            MessageType.EVALUATION,
            {
                'sentence': text,
                'speaker_id': speaker_id,
                'topic_score': topic_score,
                'novelty_score': novelty_score,
                'timestamp': timestamp
            },
            'llm'
        )
        
        print(f"Evaluated [{speaker_id}]: Topic={topic_score}, Novelty={novelty_score}")
    
    def calculate_current_scores(self) -> Dict:
        """Calculate current average scores and contribution percentages"""
        scores = {}
        total_words = sum(stats['total_words'] for stats in self.participant_stats.values())
        
        for speaker_id, stats in self.participant_stats.items():
            if stats['topic_scores']:
                avg_topic = sum(stats['topic_scores']) / len(stats['topic_scores'])
                avg_novelty = sum(stats['novelty_scores']) / len(stats['novelty_scores'])
                contribution = (stats['total_words'] / total_words * 100) if total_words > 0 else 0
                
                scores[speaker_id] = {
                    'avg_topic_relevance': round(avg_topic, 2),
                    'avg_novelty': round(avg_novelty, 2),
                    'contribution_percent': round(contribution, 2),
                    'sentence_count': len(stats['sentences'])
                }
        
        return scores
    
    def generate_meeting_summary(self) -> Dict:
        """Generate comprehensive meeting summary"""
        summary = {
            'meeting_topic': self.meeting_topic,
            'total_sentences': self.total_sentences,
            'duration_minutes': 0,  # Would be calculated from timestamps
            'participants': {},
            'key_insights': [],
            'conversation_flow': []
        }
        
        # Participant summaries
        for speaker_id, stats in self.participant_stats.items():
            if stats['sentences']:
                participant_summary = {
                    'total_sentences': len(stats['sentences']),
                    'avg_topic_relevance': round(sum(stats['topic_scores']) / len(stats['topic_scores']), 2),
                    'avg_novelty': round(sum(stats['novelty_scores']) / len(stats['novelty_scores']), 2),
                    'contribution_percent': round(stats['total_words'] / sum(s['total_words'] for s in self.participant_stats.values()) * 100, 2),
                    'top_contributions': sorted(stats['sentences'], key=lambda x: x['topic_score'] + x['novelty_score'], reverse=True)[:3]
                }
                summary['participants'][speaker_id] = participant_summary
        
        # Conversation flow (chronological)
        all_sentences = []
        for speaker_id, stats in self.participant_stats.items():
            for sentence in stats['sentences']:
                sentence['speaker_id'] = speaker_id
                all_sentences.append(sentence)
        
        summary['conversation_flow'] = sorted(all_sentences, key=lambda x: x['timestamp'])
        
        return summary
    
    def processing_loop(self):
        """Main processing loop"""
        while self.is_running:
            try:
                # Check for transcription messages
                msg = self.comm_manager.receive_message('transcription', timeout=0.1)
                if msg:
                    if msg.type == MessageType.TRANSCRIPTION:
                        self.process_transcription(msg.data)
                
                # Check for control commands
                control_msg = self.comm_manager.receive_message('control', timeout=0.1)
                if control_msg:
                    if control_msg.type == MessageType.START:
                        self.meeting_topic = control_msg.data.get('topic', '')
                        print(f"Meeting started with topic: {self.meeting_topic}")
                    elif control_msg.type == MessageType.STOP:
                        summary = self.generate_meeting_summary()
                        self.comm_manager.send_message(
                            'evaluation',
                            MessageType.EVALUATION,
                            {'summary': summary},
                            'llm'
                        )
                        break
                
                time.sleep(0.01)  # Small delay to prevent busy waiting
                
            except Exception as e:
                print(f"Error in processing loop: {e}")
                time.sleep(0.1)
    
    def start(self):
        """Start the LLM evaluator"""
        if not self.initialize_model():
            return False
        
        print("LLM Evaluator started. Waiting for transcriptions...")
        self.processing_loop()
        return True
    
    def stop(self):
        """Stop the evaluator"""
        self.is_running = False
        print("LLM Evaluator stopped")

def main():
    comm_manager = RedisCommunicationManager()
    evaluator = LLMEvaluator(comm_manager)
    
    try:
        evaluator.start()
    except KeyboardInterrupt:
        print("\nStopping LLM evaluator...")
        evaluator.stop()

if __name__ == "__main__":
    main()