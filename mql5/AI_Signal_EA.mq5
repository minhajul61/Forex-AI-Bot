//+------------------------------------------------------------------+
//|                                                AI_Signal_EA.mq5 |
//|                                                                  |
//| Reads AI-generated trade signals written by the Python bot into |
//| a shared file (terminal Common\Files folder) and executes them  |
//| as market orders. Compile in MetaEditor (F7) to produce the     |
//| .ex5 file, then attach to a chart for the same symbol the       |
//| Python side is trading.                                         |
//+------------------------------------------------------------------+
#property copyright "Forex-AI-Bot"
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

input string InpSignalFileName = "ai_signal.txt"; // Signal file name (in terminal Common\Files)
input int    InpPollSeconds    = 5;               // How often to check the signal file
input ulong  InpMagicNumber    = 20260721;        // Magic number for this EA's trades
input double InpMaxLotSize     = 1.0;             // Safety cap on lot size read from file
input double InpMinConfidence  = 0.60;            // Ignore signals below this confidence
input bool   InpEnableTrading  = false;           // Must be set true to actually send orders

CTrade trade;
long   g_lastSignalId = 0;

struct Signal
  {
   string timestamp;
   string symbol;
   string action;
   double confidence;
   double lot_size;
   double sl_pips;
   double tp_pips;
   long   signal_id;
   bool   valid;
  };

//+------------------------------------------------------------------+
int OnInit()
  {
   trade.SetExpertMagicNumber(InpMagicNumber);
   EventSetTimer(InpPollSeconds);
   if(!InpEnableTrading)
      Print("AI_Signal_EA started in DRY-RUN mode (InpEnableTrading=false). ",
            "Signals will be logged but no orders will be sent.");
   Print("Watching signal file: ", InpSignalFileName);
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
  }

//+------------------------------------------------------------------+
void OnTimer()
  {
   Signal sig = ReadSignalFile(InpSignalFileName);
   if(!sig.valid)
      return;

   if(sig.signal_id == g_lastSignalId)
      return; // already processed this signal

   g_lastSignalId = sig.signal_id;

   if(sig.symbol != _Symbol)
     {
      Print("Signal symbol ", sig.symbol, " does not match chart symbol ", _Symbol, "; ignoring.");
      return;
     }

   if(sig.confidence < InpMinConfidence)
     {
      Print("Signal confidence ", DoubleToString(sig.confidence, 2), " below threshold; ignoring.");
      return;
     }

   ExecuteSignal(sig);
  }

//+------------------------------------------------------------------+
//| Parse the key=value signal file written by python/bridge.py      |
//+------------------------------------------------------------------+
Signal ReadSignalFile(const string filename)
  {
   Signal sig;
   sig.valid = false;
   sig.confidence = 0.0;
   sig.lot_size = 0.0;
   sig.sl_pips = 0.0;
   sig.tp_pips = 0.0;
   sig.signal_id = 0;

   int handle = FileOpen(filename, FILE_READ|FILE_TXT|FILE_COMMON|FILE_ANSI);
   if(handle == INVALID_HANDLE)
      return sig;

   int fieldCount = 0;
   while(!FileIsEnding(handle))
     {
      string line = FileReadString(handle);
      if(StringLen(line) == 0)
         continue;

      string parts[];
      int n = StringSplit(line, '=', parts);
      if(n < 2)
         continue;

      string key = parts[0];
      string value = parts[1];
      for(int i = 2; i < n; i++) // rejoin in case the value itself contained '='
         value += "=" + parts[i];

      if(key == "timestamp")       { sig.timestamp  = value; fieldCount++; }
      else if(key == "symbol")     { sig.symbol     = value; fieldCount++; }
      else if(key == "action")     { sig.action     = value; fieldCount++; }
      else if(key == "confidence") { sig.confidence = StringToDouble(value); fieldCount++; }
      else if(key == "lot_size")   { sig.lot_size   = StringToDouble(value); fieldCount++; }
      else if(key == "sl_pips")    { sig.sl_pips    = StringToDouble(value); fieldCount++; }
      else if(key == "tp_pips")    { sig.tp_pips    = StringToDouble(value); fieldCount++; }
      else if(key == "signal_id")  { sig.signal_id  = StringToInteger(value); fieldCount++; }
     }
   FileClose(handle);

   sig.valid = (fieldCount >= 8 && sig.signal_id > 0);
   return sig;
  }

//+------------------------------------------------------------------+
double PipSize()
  {
   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   if(digits == 3 || digits == 5)
      return point * 10;
   return point;
  }

//+------------------------------------------------------------------+
bool HasOpenPosition(const long direction)
  {
   if(!PositionSelect(_Symbol))
      return false;
   if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber)
      return false;

   long type = PositionGetInteger(POSITION_TYPE);
   if(direction > 0)
      return type == POSITION_TYPE_BUY;
   return type == POSITION_TYPE_SELL;
  }

//+------------------------------------------------------------------+
void ClosePositionIfOpposite(const long direction)
  {
   if(!PositionSelect(_Symbol))
      return;
   if(PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber)
      return;

   long type = PositionGetInteger(POSITION_TYPE);
   bool isOppositeOfBuy  = (direction > 0 && type == POSITION_TYPE_SELL);
   bool isOppositeOfSell = (direction < 0 && type == POSITION_TYPE_BUY);

   if(isOppositeOfBuy || isOppositeOfSell)
      trade.PositionClose(_Symbol);
  }

//+------------------------------------------------------------------+
void ExecuteSignal(const Signal &sig)
  {
   if(sig.action == "HOLD")
      return;

   long direction = 0;
   if(sig.action == "BUY")
      direction = 1;
   else if(sig.action == "SELL")
      direction = -1;
   else
     {
      Print("Unknown action in signal: ", sig.action);
      return;
     }

   if(!InpEnableTrading)
     {
      Print("[DRY-RUN] Would execute ", sig.action, " ", sig.lot_size,
            " lots on ", sig.symbol, " (confidence=", DoubleToString(sig.confidence, 2), ")");
      return;
     }

   ClosePositionIfOpposite(direction);

   if(HasOpenPosition(direction))
      return; // already positioned in this direction

   double lot = MathMin(sig.lot_size, InpMaxLotSize);
   if(lot <= 0)
      lot = 0.01;

   double pip = PipSize();
   double price = (direction > 0) ? SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                                   : SymbolInfoDouble(_Symbol, SYMBOL_BID);

   double sl = (sig.sl_pips > 0) ? price - direction * sig.sl_pips * pip : 0.0;
   double tp = (sig.tp_pips > 0) ? price + direction * sig.tp_pips * pip : 0.0;

   int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   sl = NormalizeDouble(sl, digits);
   tp = NormalizeDouble(tp, digits);

   bool ok;
   if(direction > 0)
      ok = trade.Buy(lot, _Symbol, 0.0, sl, tp, "AI_Signal_EA");
   else
      ok = trade.Sell(lot, _Symbol, 0.0, sl, tp, "AI_Signal_EA");

   if(!ok)
      Print("Trade failed: ", trade.ResultRetcodeDescription());
   else
      Print("Executed ", sig.action, " ", lot, " lots on ", _Symbol,
            " (confidence=", DoubleToString(sig.confidence, 2), ")");
  }
//+------------------------------------------------------------------+
