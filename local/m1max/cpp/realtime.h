#pragma once
#include "speech.h"
#include <CommonCrypto/CommonDigest.h>

inline string base64_bytes(const string& raw){
    static constexpr char abc[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    string out;
    unsigned bits=0,n=0;
    for(unsigned char c:raw){
        bits=(bits<<8)|c;
        n+=8;
        while(n>=6){n-=6;out+=abc[(bits>>n)&63];}
    }
    if(n) out+=abc[(bits<<(6-n))&63];
    while(out.size()%4) out+='=';
    return out;
}

struct WebSocket {
    Http& client;
    explicit WebSocket(Http& c):client(c){
        if(!c.upgrade || c.ws_version!="13" || c.ws_key.size()!=24 || Tokenizer::unbase64(c.ws_key).size()!=16)
            throw invalid_argument("Expected WebSocket handshake");
        auto key=c.ws_key+"258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
        unsigned char digest[CC_SHA1_DIGEST_LENGTH];
        CC_SHA1(key.data(),CC_LONG(key.size()),digest);
        c.started=true;
        c.send_all("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: "+
                   base64_bytes(string(reinterpret_cast<char*>(digest),sizeof(digest)))+"\r\n\r\n");
    }
    void send(const string& data,int opcode=1){
        string frame(1,char(128|opcode));
        int size=data.size()<126?0:data.size()<=65535?2:8;
        frame+=char(size==0?data.size():size==2?126:127);
        for(int i=size-1;i>=0;i--) frame+=char(uint64_t(data.size())>>(8*i));
        client.send_all(frame+data);
    }
    string read(size_t n){
        string buf(n,'\0');
        for(size_t i=0;i<n;){
            auto count=recv(client.fd,buf.data()+i,n-i,0);
            if(count<=0) throw Disconnected{};
            i+=count;
        }
        return buf;
    }
    int receive(){
        client.body.clear();
        int type=0;
        for(;;){
            string head=read(2);
            int op=head[0]&15;
            uint64_t n=head[1]&127;
            if((head[0]&112) || !(head[1]&128) || (op>=8 && (n>125 || !(head[0]&128))))
                throw invalid_argument("Invalid WebSocket frame");
            if(n>=126){
                auto extended=read(n==126?2:8);
                n=0;
                for(unsigned char c:extended) n=(n<<8)|c;
            }
            if(n>2097152-client.body.size()) throw invalid_argument("WebSocket message too large");
            auto mask=read(4),data=read(n);
            for(size_t i=0;i<n;i++) data[i]^=mask[i%4];
            if(op==8){send("",8);throw Disconnected{};}
            if(op==9){send(data,10);continue;}
            if(op==10) continue;
            if((!type && op!=1 && op!=2) || (type && op)) throw invalid_argument("Bad frame type");
            if(op) type=op;
            client.body+=data;
            if(head[0]&128) return type;
        }
    }
};

#ifdef NATIVE_SPEECH
inline void transcribe_socket(WebSocket& ws,Speech& speech,const string& key){
    if(ws.receive()!=1) throw invalid_argument("Missing start");
    auto start=ws.client.parse();
    if(str(get(start.get(),"type"))!="start") throw invalid_argument("Missing start");
    if(!key.empty() && key!=ws.client.credential && str(get(start.get(),"api_key"))!=key)
        throw invalid_argument("Authentication required");
    string lang=get(start.get(),"language")?str(get(start.get(),"language")):"auto";
    ws.send(R"({"type":"ready"})");
    string transcript;
    vector<float> samples;
    auto commit=[&]{
        if(samples.empty()) return;
        auto text=speech.recognize(samples,lang,"");
        samples.clear();
        transcript+=text;
        ws.send("{\"type\":\"transcript.delta\",\"delta\":"+json_quote(text)+"}");
    };
    for(;;){
        if(ws.receive()==1){
            auto event=ws.client.parse();
            if(str(get(event.get(),"type"))!="stop") throw invalid_argument("Expected stop");
            commit();
            ws.send("{\"type\":\"transcript.done\",\"text\":"+json_quote(transcript)+"}");
            ws.send(string("\x03\xe8",2),8);
            return;
        }
        auto& bytes=ws.client.body;
        if(bytes.size()%2) throw invalid_argument("Expected PCM16");
        for(size_t i=0;i<bytes.size();i+=2){
            int16_t v;
            memcpy(&v,&bytes[i],2);
            samples.push_back(v/32768.f);
            if(samples.size()==16000*8) commit();
        }
    }
}

inline void voice_socket(WebSocket& ws,Speech& speech,Registry& models,Sampling options){
    string id=models.primary;
    string prefix="/v1/realtime?model=";
    if(ws.client.path.starts_with(prefix)) id=ws.client.path.substr(prefix.size());
    if(!models.paths.contains(id)) throw invalid_argument("Unknown voice model");
    string language="auto",voice,pcm,transcript;
    auto history=own(json_object_new_array());
    auto session=[&](string kind){
        ws.send("{\"type\":\"session."+kind+"\",\"session\":{\"type\":\"realtime\",\"model\":"+json_quote(id)+"}}");
    };
    session("created");
    options.limit=128;
    int serial=0;
    while(ws.receive()==1){
        auto event=ws.client.parse();
        auto type=str(get(event.get(),"type"));
        if(type=="session.update"){
            auto s=get(event.get(),"session");
            if(auto v=get(s,"instructions")){
                if(length(history.get())) throw invalid_argument("Set instructions before the first turn");
                add_json(history.get(),"{\"role\":\"system\",\"content\":"+json_quote(str(v))+"}");
            }
            if(auto v=get(s,"language")) language=str(v);
            if(auto v=get(get(get(s,"audio"),"output"),"voice")) voice=str(v);
            options.limit=integer(s,"max_output_tokens",options.limit,1,512);
            session("updated");
        }else if(type=="input_audio_buffer.append"){
            auto data=Tokenizer::unbase64(str(get(event.get(),"audio")));
            if(data.size()%2 || data.size()+pcm.size()>48000*60) throw invalid_argument("Expected up to 60 s PCM16");
            pcm+=data;
        }else if(type=="input_audio_buffer.clear"){
            pcm.clear();
            ws.send(R"({"type":"input_audio_buffer.cleared"})");
        }else if(type=="input_audio_buffer.commit"){
            if(pcm.empty()) throw invalid_argument("Missing PCM16 audio");
            transcript=speech.recognize(read_audio(wave(pcm,24000)),language,"");
            pcm.clear();
            if(transcript.empty()) throw invalid_argument("No speech detected");
            add_json(history.get(),"{\"role\":\"user\",\"content\":"+json_quote(transcript)+"}");
            ws.send(R"({"type":"input_audio_buffer.committed"})");
            ws.send("{\"type\":\"conversation.item.input_audio_transcription.completed\",\"transcript\":"+json_quote(transcript)+"}");
        }else if(type=="response.create" && !transcript.empty()){
            auto& engine=models.load(id);
            auto tokens=engine.tokenizer.chat(history.get());
            if(tokens.size()+options.limit>16384) throw invalid_argument("Session too long");
            string rid="resp_"+to_string(++serial);
            string ids=",\"response_id\":"+json_quote(rid)+",\"item_id\":"+json_quote("audio_"+rid)+",\"output_index\":0,\"content_index\":0";
            ws.send("{\"type\":\"response.created\",\"response\":{\"id\":"+json_quote(rid)+",\"status\":\"in_progress\"}}");
            Text text;
            text.emit=[&](const string& delta){
                ws.send("{\"type\":\"response.output_audio_transcript.delta\""+ids+",\"delta\":"+json_quote(delta)+"}");
            };
            auto stats=generate(engine.weights,tokens,options,[&](int token){
                text.pending+=engine.tokenizer.tokens.at(token);
                return text.flush();
            },nullptr,nullptr,engine.projection.get());
            models.requests++;
            models.generated+=stats.generated;
            text.flush(true);
            auto content=json_quote(text.output);
            add_json(history.get(),"{\"role\":\"assistant\",\"content\":"+content+"}");
            transcript.clear();
            auto wav=synthesize(text.output,voice,language=="en"?"en-US":"zh-CN",1,true);
            uint32_t rate;
            memcpy(&rate,wav.data()+24,4);
            string audio;
            for(size_t i=0;i*rate/24000<(wav.size()-44)/2;i++)
                audio.append(wav,44+2*(i*rate/24000),2);
            for(size_t i=0;i<audio.size();i+=12000)
                ws.send("{\"type\":\"response.output_audio.delta\""+ids+",\"delta\":"+json_quote(base64_bytes(audio.substr(i,12000)))+"}");
            ws.send("{\"type\":\"response.output_audio.done\""+ids+"}");
            ws.send("{\"type\":\"response.output_audio_transcript.done\""+ids+",\"transcript\":"+content+"}");
            ws.send("{\"type\":\"response.done\",\"response\":{\"id\":"+json_quote(rid)+",\"status\":\"completed\"}}");
        }else throw invalid_argument("Unsupported voice event or missing committed audio");
    }
}
#endif
