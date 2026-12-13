#pragma once
#include "args.h"

namespace cli {
inline string app_root(){
    auto exe=self().string();
    auto i=exe.find(".app/Contents/");
    return i==string::npos?"":exe.substr(0,i+4);
}
inline bool brew_install(){
    auto exe=self().string();
    return exe.find("/Cellar/")!=string::npos||exe.find("/homebrew/")!=string::npos;
}
inline Json control(string command,double remaining){
    sockaddr_un addr{};
    auto path=home()/"Library/Application Support/oMLX/control.sock";
    addr.sun_family=AF_UNIX;
    if(strlcpy(addr.sun_path,path.c_str(),sizeof(addr.sun_path))>=sizeof(addr.sun_path))throw runtime_error("Socket path too long");
    int fd=socket(AF_UNIX,SOCK_STREAM,0);
    if(fd<0)throw system_error(errno,generic_category());
    Http channel(fd);
    auto ms=long(clamp(remaining*1000.,1.,2000.));
    timeval t{ms/1000,int(ms%1000)*1000};
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&t,sizeof(t));
    if(connect(fd,(sockaddr*)&addr,sizeof addr))throw system_error(errno,generic_category());
    try{channel.send_all("{\"command\":"+json_quote(command)+"}\n");}
    catch(Disconnected&){throw runtime_error("Control socket closed");}
    string response;
    while(response.size()<65536&&response.find('\n')==string::npos){
        char b[4096];ssize_t n=recv(fd,b,sizeof b,0);
        if(n<0)throw system_error(errno,generic_category());
        if(!n)break;
        response.append(b,n);
    }
    return own(json_tokener_parse(response.c_str()));
}
inline int lifecycle(const Arguments& a){
    auto cmd=a.cmd;
    auto bundle=app_root();
    if(bundle.empty()){
        if(brew_install()){
            if(which("brew").empty()){cout<<"Homebrew is not available on PATH.\n";return 1;}
            return execute({"brew","services",cmd,"omlx"});
        }
        cout<<(cmd=="start"?"Background start is available for the macOS app and Homebrew installs.\nFor this install, run foreground server mode with: omlx serve\n":"Background stop/restart requires the macOS app or Homebrew service.\n");
        return 1;
    }
    double timeout=positive(a.arg("timeout","60"));
    auto start=Clock::now();
    if(cmd!="stop")run({"/usr/bin/open","-gj",bundle},timeout,false);
    Json reply=own(json_object_new_object());
    while(true){
        try{reply=control(cmd,timeout-seconds(start));break;}
        catch(const system_error& e){
            if(cmd=="stop"){cout<<"oMLX stopped\n";return 0;}
            if(seconds(start)>=timeout)throw runtime_error("Could not reach oMLX.app control socket: "+string(e.what()));
            this_thread::sleep_for(chrono::milliseconds(200));
        }
    }
    if(!flag(reply.get(),"ok")){cout<<value(reply.get(),"message","oMLX "+cmd+" failed")<<"\n";return 1;}
    if(cmd=="stop"){cout<<"oMLX stopped\n";return 0;}
    if(!a.has("no-wait")){
        start=Clock::now();
        for(;;){
            reply=control("status",timeout-seconds(start));
            auto state=value(reply.get(),"state","unknown");
            if(state=="running"||state=="unresponsive")break;
            if(seconds(start)>=timeout){cout<<"oMLX server is "<<state<<" after "<<timeout<<"s.\n";return 1;}
            this_thread::sleep_for(chrono::milliseconds(500));
        }
    }
    cout<<"oMLX server "<<(cmd=="restart"?"restarted":value(reply.get(),"state"))<<" on port "<<value(reply.get(),"port")<<"\n";
    return 0;
}
inline int diagnose(){
    auto logs=home()/"Library/Application Support/oMLX/logs";
    auto pid=run({"/usr/bin/pgrep","-af","oMLX"},5,false);
    cout<<"oMLX menubar diagnostics\n"<<string(40,'=')<<"\nmacOS:          "<<run({"/usr/bin/sw_vers","-productVersion"})
        <<"\nBundle ID:      app.omlx\nApp installed:  "<<(fs::exists("/Applications/oMLX.app")?"yes":"NO (install DMG first)")
        <<"\nMenubar app:    "<<(pid.empty()?"NOT running":"running\nPID:            "+pid.substr(0,pid.find_first_of(" \n")))
        <<"\nLog dir:        "<<logs.string()<<"\n";
    Strings hits;
    for(string name:{"menubar.log","server.log"}){
        ifstream file(logs/name,ios::ate);
        if(!file)continue;
        file.seekg(max<streamoff>(0,streamoff(file.tellg())-131072));
        for(string line;getline(file,line);)if(!line.empty()&&(name=="menubar.log"||regex_search(line,regex("menubar visibility probe|NSStatusItem|ControlCenter|Menu Bar"))))
            hits.push_back("  ["+name+"] "+line);
    }
    if(hits.empty())cout<<"\nNo visibility log entries found (app may not have probed yet).\n";
    else{
        cout<<"\nRecent visibility log entries (last 10):\n";
        for(size_t i=hits.size()>10?hits.size()-10:0;i<hits.size();i++)cout<<hits[i]<<"\n";
    }
    cout<<"\nIf the icon is missing on macOS Tahoe (26.x):\n  1. In the oMLX app: Settings > Appearance > Menu Bar Icon > Restore\n"
          "  2. Or turn it back on in System Settings > Menu Bar\n     open 'x-apple.systempreferences:com.apple.ControlCenter-Settings.extension?MenuBar'\n"
          "  3. If oMLX isn't in the list, quit the app and relaunch oMLX.app\n\n"
          "Note: Restore edits ControlCenter's own StatusKit approval, which\nneeds Full Disk Access. Without it, use the System Settings toggle.\n\n"
          "If the log shows notch=true, the icon is behind the camera notch:\n  the menu bar is full. Quit or turn off a few other menu bar icons,\n  or use a menubar manager like Ice or Bartender.\n";
    return 0;
}
}
