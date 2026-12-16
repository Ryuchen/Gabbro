#pragma once
#include "http.h"
#include "media.h"
#include "staged_file.h"
#include <AudioToolbox/AudioToolbox.h>
#include <map>

inline vector<float> read_audio(const string& data){
    if(data.empty()) throw invalid_argument("Missing audio file");
    StagedFile audio(StagedFile::media_path("audio.XXXXXX"));
    audio.write_contents(data);
    audio.finish();
    const auto& path=audio.name();
    auto url=CFURLCreateFromFileSystemRepresentation(nullptr,reinterpret_cast<const UInt8*>(path.data()),path.size(),false);
    if(!url) throw runtime_error("Cannot create audio file URL");
    ExtAudioFileRef file=nullptr;
    auto err=ExtAudioFileOpenURL(url,&file);
    CFRelease(url);
    if(err) throw invalid_argument("Cannot open audio");
    unique_ptr<remove_pointer_t<ExtAudioFileRef>,decltype(&ExtAudioFileDispose)> owner(file,ExtAudioFileDispose);
    AudioStreamBasicDescription fmt{16000,kAudioFormatLinearPCM,kAudioFormatFlagIsFloat|kAudioFormatFlagIsPacked,4,1,4,1,32,0};
    if(ExtAudioFileSetProperty(file,kExtAudioFileProperty_ClientDataFormat,sizeof(fmt),&fmt))
        throw invalid_argument("Cannot convert to mono 16 kHz");
    vector<float> samples;
    float part[4096];
    for(;;){
        UInt32 frames=4096;
        AudioBufferList buffers{1,{{1,sizeof(part),part}}};
        if(ExtAudioFileRead(file,&frames,&buffers)) throw invalid_argument("Cannot decode audio");
        if(!frames) break;
        if(samples.size()+frames>16000*600) throw invalid_argument("Audio exceeds 10 minutes");
        for(unsigned i=0;i<frames;i++) if(!isfinite(part[i])) throw invalid_argument("Invalid PCM sample");
        samples.insert(samples.end(),part,part+frames);
    }
    if(samples.empty()) throw invalid_argument("Empty recording");
    return samples;
}

inline map<string,string> multipart(Http& client){
    auto start=client.content_type.find("boundary=");
    if(!client.content_type.starts_with("multipart/form-data;") || start==string::npos)
        throw invalid_argument("Expected multipart form data");
    auto value=client.content_type.substr(start+9);
    if(value.size()>1 && value.front()=='"' && value.back()=='"') value=value.substr(1,value.size()-2);
    if(value.empty() || value.size()>100) throw invalid_argument("Invalid boundary");
    auto delimiter="--"+value;
    auto& body=client.body;
    map<string,string> fields;
    size_t i=0;
    while(body.compare(i,delimiter.size(),delimiter)==0){
        i+=delimiter.size();
        if(body.compare(i,2,"--")==0) return fields;
        auto end=body.find("\r\n\r\n",i);
        if(end==string::npos || end-i>4096 || fields.size()>=24) break;
        auto header=body.substr(i,end-i);
        auto pos=header.find(" name=\"");
        if(pos==string::npos) break;
        pos+=7;
        auto last=header.find('"',pos);
        auto next=body.find("\r\n"+delimiter,end+4);
        if(last==string::npos || next==string::npos) break;
        string key=header.substr(pos,last-pos);
        if(!fields.emplace(key,body.substr(end+4,next-end-4)).second) break;
        i=next+2;
    }
    throw invalid_argument("Invalid multipart body");
}

inline void filter_audio(Http& client){
    auto fields=multipart(client);
    auto samples=read_audio(fields["file"]);
    if(fields["model"]!="native-filter") throw invalid_argument("Expected native-filter");
    float in=0,out=0,peak=.001f;
    for(float& x:samples){
        out=x-in+.97f*out;
        in=x;
        x=out;
        peak=max(peak,abs(x));
    }
    string pcm;
    for(auto x:samples){
        int16_t v=clamp(x*min(4.f,.94f/peak),-1.f,1.f)*32767;
        pcm.append(reinterpret_cast<char*>(&v),2);
    }
    client.binary(wave(pcm,16000),"audio/wav");
}
