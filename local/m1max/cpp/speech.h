#pragma once
#include "http.h"
#include "media.h"
#include <AudioToolbox/AudioToolbox.h>
#include <map>
#ifdef NATIVE_SPEECH
#include <whisper.h>
#endif

inline vector<float> read_audio(const string& data){
    if(data.empty()) throw invalid_argument("Missing audio file");
    string path=string(getenv("TMPDIR"))+"/audio.XXXXXX";
    int fd=mkstemp(path.data());
    if(fd<0) throw runtime_error("Audio staging failed");
    struct Cleanup {string path; ~Cleanup(){unlink(path.c_str());}} cleanup{path};
    auto n=write(fd,data.data(),data.size());
    close(fd);
    if(n!=ssize_t(data.size())) throw runtime_error("Incomplete audio file");
    auto url=CFURLCreateFromFileSystemRepresentation(nullptr,reinterpret_cast<const UInt8*>(path.data()),path.size(),false);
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

struct Speech {
    string path;
#ifdef NATIVE_SPEECH
    unique_ptr<whisper_context,decltype(&whisper_free)> context{nullptr,whisper_free};
    string recognize(const vector<float>& samples,string language,string prompt,Http* stream=nullptr){
        if(language.empty()) language="auto";
        if(language!="auto" && whisper_lang_id(language.c_str())<0) throw invalid_argument("Unknown language");
        if(!context){
            auto opts=whisper_context_default_params();
            opts.use_gpu=false;
            context.reset(whisper_init_from_file_with_params(path.c_str(),opts));
            if(!context) throw runtime_error("Cannot initialize Whisper");
        }
        auto p=whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        p.language=language.c_str();
        p.initial_prompt=prompt.c_str();
        p.no_context=true;
        p.n_threads=4;
        p.print_progress=p.print_realtime=p.print_timestamps=false;
        struct Sink {Http* client;bool disconnected=false;} sink{stream};
        if(stream){
            stream->stream();
            p.new_segment_callback_user_data=&sink;
            p.new_segment_callback=[](whisper_context* ctx,whisper_state*,int count,void* data){
                auto& s=*static_cast<Sink*>(data);
                int n=whisper_full_n_segments(ctx);
                try{
                    for(int i=n-count;i<n && !s.disconnected;i++)
                        s.client->event("{\"type\":\"transcript.text.delta\",\"delta\":"+
                                        json_quote(whisper_full_get_segment_text(ctx,i))+"}");
                }catch(const Disconnected&){s.disconnected=true;}
            };
        }
        if(whisper_full(context.get(),p,samples.data(),int(samples.size()))) throw runtime_error("Transcription failed");
        if(sink.disconnected) throw Disconnected{};
        string text;
        for(int i=0;i<whisper_full_n_segments(context.get());i++) text+=whisper_full_get_segment_text(context.get(),i);
        return text;
    }
#endif
    void route(Http& client){
        auto fields=multipart(client);
        auto samples=read_audio(fields["file"]);
        if(client.path=="/v1/audio/process"){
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
            return;
        }
#ifdef NATIVE_SPEECH
        auto format=fields["response_format"];
        if(!format.empty() && format!="json" && format!="text" && format!="verbose_json")
            throw invalid_argument("Expected text, json or verbose_json");
        bool stream=fields["stream"]=="true";
        if(!filesystem::is_regular_file(path)){client.error("No speech model","503 Service Unavailable");return;}
        string text=recognize(samples,fields["language"],fields["prompt"],stream?&client:nullptr);
        if(stream) client.event("{\"type\":\"transcript.text.done\",\"text\":"+json_quote(text)+"}");
        else if(format=="text") client.binary(text,"text/plain; charset=utf-8");
        else if(format=="verbose_json"){
            string segments;
            auto ctx=context.get();
            for(int i=0;i<whisper_full_n_segments(ctx);i++){
                if(i) segments+=",";
                segments+="{\"id\":"+to_string(i)+",\"start\":"+to_string(whisper_full_get_segment_t0(ctx,i)/100.)+
                    ",\"end\":"+to_string(whisper_full_get_segment_t1(ctx,i)/100.)+
                    ",\"text\":"+json_quote(whisper_full_get_segment_text(ctx,i))+"}";
            }
            client.respond("{\"text\":"+json_quote(text)+",\"segments\":["+segments+"],\"duration\":"+
                to_string(samples.size()/16000.)+",\"language\":"+json_quote(whisper_lang_str(whisper_full_lang_id(ctx)))+"}");
        }else client.respond("{\"text\":"+json_quote(text)+"}");
#else
        client.error("Speech recognition not built","503 Service Unavailable");
#endif
    }
};
