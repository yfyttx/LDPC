/*
 * Variable_Node.cpp
 *
 * Created on: 23 Dec, 2014
 * Author: Mehrdad Tahernia
 */
#include "Variable_Node.h"
#include "Channel.h"
#include "Check_Node.h"
#include "Edge.h"
#include "Message.h"

// 注意：已移除 PNC_Channel.h 引用以支持纯 BSC/AWGN 编译

/*************************************************************************
 *
 * Variable node
 *
 *************************************************************************/

node &variable_node::AdjacentNode(int index) {
    return GetEdge(index).RightNode();
}

message &variable_node::CalcRightboundMessage(int rightbound_index)
// rightbound_index is -1 if calculation is meant for final estimate
{
    static message Aux;

    Aux = InitialMessage;

    for (int i = 0; i < GetDegree(); i++) {
        // ignore intrinsic information
        if (i == rightbound_index)
            continue;

        Aux *= GetEdge(i).LeftBoundMessage;
    }

    Aux.Normalize();

    return Aux;
}

void variable_node::CalcFinalMessage() {
    FinalEstimate = CalcRightboundMessage(/* NO rightbound index */ -1);
    DecSymbol = FinalEstimate.Decision();
}

void variable_node::CalcAllRightboundMessages() {
    for (int i = 0; i < GetDegree(); i++)
        GetEdge(i).RightBoundMessage = CalcRightboundMessage(/* rightbound index */ i);

    CalcFinalMessage();
}

// Generates channel message (Generic for AWGN, BSC, etc.)
message &GenerateChannelMessage(GFq v, channel &TransmitChannel, mapping &MapInUse,
                                double ChannelOut) {
    static message InitialMessage;
    int q = MapInUse.GetQ();
    double CandidateIn;

    // Generate InitialMessage
    InitialMessage.Set_q(q);

    // 计算每个可能的域元素 i 的后验概率
    for (GFq i(0); i.val < q; i.val++) {
        // 假设 v 是发送的符号，MapInUse 负责符号映射
        // 如果是全零码字仿真，v 通常为 0
        CandidateIn = MapInUse.map(i + v);
        InitialMessage[i.val] = TransmitChannel.CalcProbForInput(ChannelOut, CandidateIn);
    }

    InitialMessage.Normalize(); // Make valid probability vector

    return InitialMessage;
}

// [已注释] 移除 PNC 特定代码以解决链接错误
/*
message &GenerateChannelMessage_PNC(channel &TransmitChannel, mapping &MapInUse, double ChannelOut)
{ static message InitialMessage; int q = MapInUse.GetQ(); double CandidateIn; GFq N;
    // Generate InitialMessage

    InitialMessage.Set_q(q);
    InitialMessage.Clear();
    for (GFq A(0); A.val < q; A.val++)
        for (GFq B(0); B.val < q; B.val++) {
            N = (dynamic_cast<PNC_Channel&>(TransmitChannel)).alpha * A +
(dynamic_cast<PNC_Channel&>(TransmitChannel)).beta * B; CandidateIn =
MapInUse.map(A)*(dynamic_cast<PNC_Channel&>(TransmitChannel)).h_A +
MapInUse.map(B)*(dynamic_cast<PNC_Channel&>(TransmitChannel)).h_B; InitialMessage[N.val] =
InitialMessage[N.val] + TransmitChannel.CalcProbForInput(ChannelOut, CandidateIn);
        }
    InitialMessage.Normalize();    // Make valid probability vector

    return InitialMessage;
}
*/

void variable_node::Initialize(channel &TransmitChannel, double ChannelOut) {
    // 恢复使用通用的消息生成函数
    // 'v' 是当前变量节点的真实值（在 node 类中定义）
    // '*MapInUse' 是当前变量节点持有的映射指针
    InitialMessage = GenerateChannelMessage(v, TransmitChannel, *MapInUse, ChannelOut);

    // 如果您原本强制使用 PNC，现在改回通用逻辑：
    // InitialMessage = GenerateChannelMessage_PNC(TransmitChannel, *MapInUse,ChannelOut);

    FinalEstimate = InitialMessage;

    // Generate Rightbound messages
    for (int j = 0; j < degree; j++)
        GetEdge(j).RightBoundMessage = InitialMessage;
}

bool variable_node::IsRightConnectedTo(node *n) {
    for (int i = 0; i < degree; i++)
        if (&edges[i]->RightNode() == n)
            return true;

    return false;
}
