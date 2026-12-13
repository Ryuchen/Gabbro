#pragma once
#include <CoreGraphics/CoreGraphics.h>
#include <functional>
#include <string>
#include <vector>

using FramePair = std::function<void(double,CGImageRef,CGImageRef)>;
void video_frames(const std::string& data,const FramePair& consume);
struct Voice {std::string id,name,language;};
std::vector<Voice> system_voices();
std::string synthesize(const std::string& input,const std::string& voice,
                       const std::string& language,double speed,bool wav);
std::string wave(const std::string& pcm,unsigned rate);
