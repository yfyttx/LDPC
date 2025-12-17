#ifndef REPORT_H_
#define REPORT_H_

#include <fstream>
#include <iostream> // 必须加上这个

// 让这个文件也知道 cout 是啥
using std::cout;
using std::endl;

/************************************************************************
 * Cout
 ************************************************************************/
// Operator Overloading Declaration
std::ifstream &operator>>(std::ifstream &file, double &d);
std::ifstream &operator>>(std::ifstream &file, int &num);

//=========================================================================================
class reportbuf : public std::streambuf {
  public:
    int IsDirectedToErr;
    FILE *fp;

  public:
    reportbuf() : IsDirectedToErr(0), fp(NULL) {
    }
    void OpenFile(char *FileName);
    virtual int overflow(int nCh);
    virtual int underflow();
    ~reportbuf() {
        if (!IsDirectedToErr && fp != NULL) // 加个非空判断更安全
            fclose(fp);
    }
};
//=========================================================================================

extern reportbuf ReportBuf;    // Already defined in .c file
extern std::ostream ReportOut; // Already defined in .c file

// ❌ 务必注释掉下面这行，否则会和 main.cpp 中的 std::cout 冲突
// #define cout ReportOut
//=========================================================================================

#endif /* REPORT_H_ */
