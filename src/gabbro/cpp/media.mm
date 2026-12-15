#import <AVFoundation/AVFoundation.h>
#include "media.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unistd.h>

using namespace std;

void video_frames(const string& data,const FramePair& consume){
    @autoreleasepool {
        if(data.size()<12 || data.compare(4,4,"ftyp")) throw invalid_argument("Expected MP4 or MOV");
        string path=string(getenv("TMPDIR"))+"/frames.XXXXXX.mp4";
        int fd=mkstemps(path.data(),4);
        if(fd<0) throw runtime_error("Video staging failed");
        struct Cleanup {string path; ~Cleanup(){unlink(path.c_str());}} cleanup{path};
        auto n=write(fd,data.data(),data.size());
        close(fd);
        if(n!=ssize_t(data.size())) throw runtime_error("Incomplete video file");
        NSURL* url=[NSURL fileURLWithPath:@(path.c_str())];
        AVURLAsset* asset=[AVURLAsset URLAssetWithURL:url options:@{
            AVURLAssetReferenceRestrictionsKey:@(AVAssetReferenceRestrictionForbidAll)
        }];
        double seconds=CMTimeGetSeconds(asset.duration);
        if(!isfinite(seconds) || seconds<=0 || seconds>600) throw invalid_argument("Expected a clip up to ten minutes");
        auto generator=[AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        generator.appliesPreferredTrackTransform=YES;
        generator.maximumSize=CGSizeMake(768,768);
        generator.requestedTimeToleranceBefore=kCMTimeZero;
        generator.requestedTimeToleranceAfter=kCMTimeZero;
        int pairs=clamp(int(ceil(seconds)),1,8);
        for(int i=0;i<pairs;i++){
            double midpoint=0;
            auto sample=[&](double time){
                CMTime actual;
                CGImageRef image=[generator copyCGImageAtTime:CMTimeMakeWithSeconds(time,60000)
                                                   actualTime:&actual error:nullptr];
                if(!image) throw invalid_argument("Cannot decode video frame");
                midpoint+=CMTimeGetSeconds(actual)*0.5;
                return unique_ptr<CGImage,decltype(&CGImageRelease)>(image,CGImageRelease);
            };
            auto a=sample((i+.25)*seconds/pairs),b=sample((i+.75)*seconds/pairs);
            consume(midpoint,a.get(),b.get());
        }
    }
}

vector<Voice> system_voices(){
    @autoreleasepool {
        vector<Voice> voices;
        for(AVSpeechSynthesisVoice* v in AVSpeechSynthesisVoice.speechVoices)
            voices.push_back({v.identifier.UTF8String,v.name.UTF8String,v.language.UTF8String});
        return voices;
    }
}

struct Recording {
    string pcm;
    double rate=0;
    bool complete=false,failed=false;
    NSLock* lock=[NSLock new];
};

string synthesize(const string& input,const string& voice,const string& language,double speed,bool wav){
    @autoreleasepool {
        if(input.empty() || input.size()>3000 || input.find('\0')!=string::npos)
            throw invalid_argument("Expected 1 to 3000 UTF-8 bytes");
        auto speaker=voice.empty()?[AVSpeechSynthesisVoice voiceWithLanguage:@(language.c_str())]
                                  :[AVSpeechSynthesisVoice voiceWithIdentifier:@(voice.c_str())];
        if(!speaker) throw invalid_argument("Unknown installed voice or language");
        auto utterance=[AVSpeechUtterance speechUtteranceWithString:@(input.c_str())];
        utterance.voice=speaker;
        utterance.rate=clamp(float(AVSpeechUtteranceDefaultSpeechRate*speed),
                             AVSpeechUtteranceMinimumSpeechRate,AVSpeechUtteranceMaximumSpeechRate);
        auto synth=[AVSpeechSynthesizer new];
        auto out=make_shared<Recording>();
        [synth writeUtterance:utterance toBufferCallback:^(AVAudioBuffer* buffer) {
            AVAudioPCMBuffer* part=(AVAudioPCMBuffer*)buffer;
            [out->lock lock];
            if(!part.frameLength) out->complete=true;
            else if(out->pcm.size()>32000000 || (!part.floatChannelData && !part.int16ChannelData))
                out->failed=true;
            else {
                out->rate=part.format.sampleRate;
                for(unsigned i=0;i<part.frameLength;i++){
                    int16_t v=part.int16ChannelData?part.int16ChannelData[0][i*part.stride]:
                        int16_t(clamp(part.floatChannelData[0][i*part.stride],-1.f,1.f)*32767);
                    out->pcm.append(reinterpret_cast<char*>(&v),2);
                }
            }
            [out->lock unlock];
        }];
        NSDate* deadline=[NSDate dateWithTimeIntervalSinceNow:30];
        while(true){
            [out->lock lock];
            bool complete=out->complete,failed=out->failed;
            [out->lock unlock];
            if(complete && !failed) break;
            if(failed || deadline.timeIntervalSinceNow<=0){
                [synth stopSpeakingAtBoundary:AVSpeechBoundaryImmediate];
                throw runtime_error("Speech synthesis did not complete");
            }
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.01]];
        }
        if(!out->rate || out->pcm.empty()) throw runtime_error("No audio from installed voice");
        if(!wav) return out->pcm;
        return wave(out->pcm,out->rate);
    }
}

string wave(const string& pcm,unsigned rate){
    string header="RIFF";
    auto put=[&](uint32_t x){header.append(reinterpret_cast<char*>(&x),4);};
    put(36+pcm.size());header+="WAVEfmt ";put(16);put(0x00010001);
    put(rate);put(2*rate);put(0x00100002);header+="data";put(pcm.size());
    return header+pcm;
}
