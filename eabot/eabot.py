# =========================================================
# CRT + SMC INSTITUTIONAL TRADING BOT
# Markets: XAUUSD, EURUSD
# Sessions: London & New York
# Timeframes: H4/H1 bias, M5 execution
# Style: Low-frequency, high-confluence
# =========================================================

from enum import Enum
from datetime import datetime
from typing import List, Optional, Dict, Tuple
import math

# ================= CONFIG ================= #

SYMBOLS = ["XAUUSD", "EURUSD"]

RISK_PER_TRADE = 0.01          # 1%
MIN_RR = 2.0

LONDON_SESSION = (7, 16)       # UTC
NY_SESSION = (13, 22)

RSI_PERIOD = 14
EMA_FAST = 50
SMA_SLOW = 200

# Minimum candles required for analysis
MIN_CANDLES_HTF = 210  # For SMA 200
MIN_CANDLES_EXEC = 20  # For structure analysis

# ================= STATE MACHINE ================= #

class TradeState(Enum):
    WAIT_BIAS = 0
    WAIT_LIQUIDITY = 1
    WAIT_STRUCTURE = 2
    WAIT_DISPLACEMENT = 3
    WAIT_FVG = 4
    EXECUTION = 5


# ================= DATA STRUCTURES ================= #

class Candle:
    """Represents a single candlestick"""
    def __init__(self, open_: float, high: float, low: float, close: float, timestamp: Optional[datetime] = None):
        # Validate candle data
        if not all(isinstance(x, (int, float)) for x in [open_, high, low, close]):
            raise ValueError("All price values must be numeric")
        
        if high < max(open_, close) or low > min(open_, close):
            raise ValueError(f"Invalid candle: high={high}, low={low}, open={open_}, close={close}")
        
        self.open = float(open_)
        self.high = float(high)
        self.low = float(low)
        self.close = float(close)
        self.timestamp = timestamp or datetime.utcnow()
    
    def __repr__(self):
        return f"Candle(O:{self.open:.5f}, H:{self.high:.5f}, L:{self.low:.5f}, C:{self.close:.5f})"


class MarketData:
    """
    Container for candles + indicator utilities
    """
    def __init__(self, candles: List[Candle]):
        if not candles:
            raise ValueError("Cannot create MarketData with empty candle list")
        if not all(isinstance(c, Candle) for c in candles):
            raise ValueError("All items must be Candle objects")
        
        self.candles = candles

    def close(self) -> List[float]:
        return [c.close for c in self.candles]

    def high(self) -> List[float]:
        return [c.high for c in self.candles]

    def low(self) -> List[float]:
        return [c.low for c in self.candles]
    
    def open(self) -> List[float]:
        return [c.open for c in self.candles]

    def ema(self, period: int) -> List[float]:
        """Calculate Exponential Moving Average"""
        if period < 1:
            raise ValueError("EMA period must be >= 1")
        
        prices = self.close()
        if len(prices) < period:
            # Return simple average for insufficient data
            return [sum(prices[:i+1]) / (i+1) for i in range(len(prices))]
        
        k = 2 / (period + 1)
        ema = [prices[0]]
        
        for price in prices[1:]:
            ema.append(price * k + ema[-1] * (1 - k))
        
        return ema

    def sma(self, period: int) -> List[float]:
        """Calculate Simple Moving Average"""
        if period < 1:
            raise ValueError("SMA period must be >= 1")
        
        prices = self.close()
        sma = []
        
        for i in range(len(prices)):
            if i < period - 1:
                # Not enough data yet, use available data
                sma.append(sum(prices[:i+1]) / (i+1))
            else:
                sma.append(sum(prices[i-period+1:i+1]) / period)
        
        return sma

    def rsi(self, period: int) -> List[float]:
        """Calculate Relative Strength Index"""
        if period < 1:
            raise ValueError("RSI period must be >= 1")
        
        prices = self.close()
        
        if len(prices) < period + 1:
            # Not enough data, return neutral RSI
            return [50.0] * len(prices)
        
        gains, losses = [], []
        
        for i in range(1, len(prices)):
            delta = prices[i] - prices[i-1]
            gains.append(max(delta, 0))
            losses.append(abs(min(delta, 0)))

        # Initial average
        if len(gains) < period:
            return [50.0] * len(prices)
        
        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period
        
        # Prevent division by zero
        if avg_loss == 0:
            avg_loss = 0.0001

        rsi = [50.0] * (period + 1)
        
        for i in range(period, len(gains)):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
            
            if avg_loss == 0:
                rsi.append(100.0)
            else:
                rs = avg_gain / avg_loss
                rsi.append(100 - (100 / (1 + rs)))
        
        return rsi


# ================= CORE BOT ================= #

class CRTSMCBot:
    """
    Smart Money Concepts (SMC) + Change in State of Delivery (CRT) Trading Bot
    """

    def __init__(self, symbol: str):
        if symbol not in SYMBOLS:
            raise ValueError(f"Symbol {symbol} not in allowed symbols: {SYMBOLS}")
        
        self.symbol = symbol
        self.state = TradeState.WAIT_BIAS
        self.bias: Optional[str] = None
        self.liquidity_level: Optional[float] = None
        self.structure_level: Optional[float] = None
        self.fvg_zone: Optional[Tuple[float, float]] = None
        self.trade_active = False
        
        # State tracking
        self.last_reset = datetime.utcnow()
        self.state_entry_time = datetime.utcnow()

    # ---------- SESSION FILTER ---------- #

    def valid_session(self) -> bool:
        """Check if current time is within trading sessions"""
        hour = datetime.utcnow().hour
        
        in_london = LONDON_SESSION[0] <= hour <= LONDON_SESSION[1]
        in_ny = NY_SESSION[0] <= hour <= NY_SESSION[1]
        
        return in_london or in_ny

    # ---------- HTF BIAS ---------- #

    def determine_bias(self, htf: MarketData) -> Optional[str]:
        """
        Determine market bias based on higher timeframe structure
        
        Returns:
            "BULLISH", "BEARISH", or None
        """
        try:
            if len(htf.candles) < SMA_SLOW:
                print(f"[{self.symbol}] Insufficient candles for bias: {len(htf.candles)} < {SMA_SLOW}")
                return None
            
            price = htf.close()[-1]
            sma200 = htf.sma(SMA_SLOW)[-1]
            
            high = max(htf.high())
            low = min(htf.low())
            equilibrium = (high + low) / 2

            # Bullish: Price above SMA200 but below equilibrium (pullback opportunity)
            if price > sma200 and price < equilibrium:
                return "BULLISH"

            # Bearish: Price below SMA200 but above equilibrium (pullback opportunity)
            if price < sma200 and price > equilibrium:
                return "BEARISH"

            return None
        
        except Exception as e:
            print(f"[{self.symbol}] Error in determine_bias: {e}")
            return None

    # ---------- LIQUIDITY SWEEP ---------- #

    def liquidity_sweep(self, data: MarketData) -> bool:
        """
        Detect liquidity sweep (stop hunt)
        """
        try:
            if len(data.candles) < 2:
                return False
            
            last = data.candles[-1]
            previous_lows = data.low()[:-1]
            previous_highs = data.high()[:-1]
            
            if not previous_lows or not previous_highs:
                return False

            if self.bias == "BULLISH":
                # Looking for sweep below recent lows
                recent_low = min(previous_lows[-20:]) if len(previous_lows) >= 20 else min(previous_lows)
                return last.low < recent_low

            if self.bias == "BEARISH":
                # Looking for sweep above recent highs
                recent_high = max(previous_highs[-20:]) if len(previous_highs) >= 20 else max(previous_highs)
                return last.high > recent_high

            return False
        
        except Exception as e:
            print(f"[{self.symbol}] Error in liquidity_sweep: {e}")
            return False

    # ---------- STRUCTURE SHIFT ---------- #

    def structure_shift(self, data: MarketData) -> bool:
        """
        Detect change in market structure (BOS - Break of Structure)
        """
        try:
            closes = data.close()
            
            if len(closes) < 11:
                return False

            if self.bias == "BULLISH":
                # Price breaks above recent highs
                recent_high = max(closes[-11:-1])
                return closes[-1] > recent_high

            if self.bias == "BEARISH":
                # Price breaks below recent lows
                recent_low = min(closes[-11:-1])
                return closes[-1] < recent_low

            return False
        
        except Exception as e:
            print(f"[{self.symbol}] Error in structure_shift: {e}")
            return False

    # ---------- DISPLACEMENT ---------- #

    def displacement(self, data: MarketData) -> bool:
        """
        Detect strong directional movement (displacement)
        """
        try:
            if len(data.candles) < 2:
                return False
            
            c1, c2 = data.candles[-2], data.candles[-1]
            
            body1 = abs(c1.close - c1.open)
            body2 = abs(c2.close - c2.open)
            
            # Prevent division by zero
            if body1 == 0:
                return body2 > 0
            
            # Current candle is 1.5x larger than previous
            is_displaced = body2 > body1 * 1.5
            
            # Also check direction matches bias
            if self.bias == "BULLISH":
                return is_displaced and c2.close > c2.open
            elif self.bias == "BEARISH":
                return is_displaced and c2.close < c2.open
            
            return False
        
        except Exception as e:
            print(f"[{self.symbol}] Error in displacement: {e}")
            return False

    # ---------- FVG DETECTION ---------- #

    def detect_fvg(self, data: MarketData) -> Optional[Tuple[float, float]]:
        """
        Detect Fair Value Gap (FVG) - imbalance in price
        
        Returns:
            Tuple of (lower_bound, upper_bound) or None
        """
        try:
            if len(data.candles) < 3:
                return None
            
            c1, c2, c3 = data.candles[-3:]

            if self.bias == "BULLISH":
                # Gap between candle 1 high and candle 3 low
                if c1.high < c3.low:
                    return (c1.high, c3.low)

            if self.bias == "BEARISH":
                # Gap between candle 3 high and candle 1 low
                if c1.low > c3.high:
                    return (c3.high, c1.low)

            return None
        
        except Exception as e:
            print(f"[{self.symbol}] Error in detect_fvg: {e}")
            return None

    # ---------- INDICATOR CONFIRM ---------- #

    def indicator_confirm(self, data: MarketData) -> bool:
        """
        Confirm setup with technical indicators
        """
        try:
            if len(data.candles) < SMA_SLOW:
                return False
            
            price = data.close()[-1]
            rsi = data.rsi(RSI_PERIOD)[-1]
            ema50 = data.ema(EMA_FAST)[-1]
            sma200 = data.sma(SMA_SLOW)[-1]

            if self.bias == "BULLISH":
                # Price above key MAs, RSI in healthy range
                return price > sma200 and price > ema50 and 50 < rsi < 70

            if self.bias == "BEARISH":
                # Price below key MAs, RSI in healthy range
                return price < sma200 and price < ema50 and 30 < rsi < 50

            return False
        
        except Exception as e:
            print(f"[{self.symbol}] Error in indicator_confirm: {e}")
            return False

    # ---------- EXECUTION ---------- #

    def execute_trade(self) -> Optional[Dict]:
        """
        Execute trade with proper risk management
        
        Returns:
            Trade dictionary with entry, stop, TP, etc.
        """
        try:
            if not self.fvg_zone or not self.liquidity_level:
                print(f"[{self.symbol}] Cannot execute: missing FVG zone or liquidity level")
                return None
            
            # Entry at middle of FVG
            entry = sum(self.fvg_zone) / 2
            stop = self.liquidity_level

            risk = abs(entry - stop)
            
            if risk == 0:
                print(f"[{self.symbol}] Cannot execute: zero risk (entry == stop)")
                return None

            if self.bias == "BULLISH":
                tp = entry + risk * MIN_RR
                # Validate trade direction
                if entry <= stop:
                    print(f"[{self.symbol}] Invalid BULLISH trade: entry {entry} <= stop {stop}")
                    return None
            else:
                tp = entry - risk * MIN_RR
                # Validate trade direction
                if entry >= stop:
                    print(f"[{self.symbol}] Invalid BEARISH trade: entry {entry} >= stop {stop}")
                    return None

            self.trade_active = True

            trade = {
                "symbol": self.symbol,
                "direction": self.bias,
                "entry": round(entry, 5),
                "stop": round(stop, 5),
                "tp": round(tp, 5),
                "risk_percent": RISK_PER_TRADE,
                "rr_ratio": MIN_RR,
                "timestamp": datetime.utcnow().isoformat(),
                "fvg_zone": self.fvg_zone,
                "state": self.state.name
            }
            
            print(f"\n{'='*60}")
            print(f"[{self.symbol}] TRADE SIGNAL GENERATED")
            print(f"Direction: {trade['direction']}")
            print(f"Entry: {trade['entry']}")
            print(f"Stop Loss: {trade['stop']}")
            print(f"Take Profit: {trade['tp']}")
            print(f"Risk: {trade['risk_percent']*100}% | R:R = 1:{trade['rr_ratio']}")
            print(f"{'='*60}\n")
            
            return trade
        
        except Exception as e:
            print(f"[{self.symbol}] Error in execute_trade: {e}")
            return None

    # ---------- STATE RESET ---------- #

    def reset_state(self):
        """Reset bot to initial state"""
        self.state = TradeState.WAIT_BIAS
        self.bias = None
        self.liquidity_level = None
        self.structure_level = None
        self.fvg_zone = None
        self.last_reset = datetime.utcnow()
        print(f"[{self.symbol}] State reset to WAIT_BIAS")

    # ---------- MAIN STATE UPDATE ---------- #

    def on_new_candle(self, htf_data: MarketData, exec_data: MarketData) -> Optional[Dict]:
        """
        Main state machine update on new candle
        
        Args:
            htf_data: Higher timeframe data (H4/H1) for bias
            exec_data: Execution timeframe data (M5) for entries
        
        Returns:
            Trade dictionary if execution triggered, else None
        """
        try:
            # Validate inputs
            if not isinstance(htf_data, MarketData) or not isinstance(exec_data, MarketData):
                raise ValueError("Invalid MarketData objects provided")
            
            # Session filter
            if not self.valid_session():
                return None
            
            # Don't process if trade already active
            if self.trade_active:
                return None
            
            # Minimum data requirements
            if len(htf_data.candles) < MIN_CANDLES_HTF:
                print(f"[{self.symbol}] Insufficient HTF data: {len(htf_data.candles)} < {MIN_CANDLES_HTF}")
                return None
            
            if len(exec_data.candles) < MIN_CANDLES_EXEC:
                print(f"[{self.symbol}] Insufficient execution data: {len(exec_data.candles)} < {MIN_CANDLES_EXEC}")
                return None

            # State machine logic
            if self.state == TradeState.WAIT_BIAS:
                self.bias = self.determine_bias(htf_data)
                if self.bias:
                    print(f"[{self.symbol}] Bias determined: {self.bias}")
                    self.state = TradeState.WAIT_LIQUIDITY
                    self.state_entry_time = datetime.utcnow()

            elif self.state == TradeState.WAIT_LIQUIDITY:
                if self.liquidity_sweep(exec_data):
                    self.liquidity_level = exec_data.candles[-1].low if self.bias == "BULLISH" \
                                           else exec_data.candles[-1].high
                    print(f"[{self.symbol}] Liquidity sweep detected at {self.liquidity_level}")
                    self.state = TradeState.WAIT_STRUCTURE
                    self.state_entry_time = datetime.utcnow()

            elif self.state == TradeState.WAIT_STRUCTURE:
                if self.structure_shift(exec_data):
                    print(f"[{self.symbol}] Structure shift confirmed")
                    self.state = TradeState.WAIT_DISPLACEMENT
                    self.state_entry_time = datetime.utcnow()

            elif self.state == TradeState.WAIT_DISPLACEMENT:
                if self.displacement(exec_data):
                    print(f"[{self.symbol}] Displacement detected")
                    self.state = TradeState.WAIT_FVG
                    self.state_entry_time = datetime.utcnow()

            elif self.state == TradeState.WAIT_FVG:
                self.fvg_zone = self.detect_fvg(exec_data)
                if self.fvg_zone and self.indicator_confirm(exec_data):
                    print(f"[{self.symbol}] FVG detected: {self.fvg_zone}")
                    print(f"[{self.symbol}] Indicators confirmed")
                    self.state = TradeState.EXECUTION
                    self.state_entry_time = datetime.utcnow()

            elif self.state == TradeState.EXECUTION:
                return self.execute_trade()

            return None
        
        except Exception as e:
            print(f"[{self.symbol}] ERROR in on_new_candle: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_status(self) -> Dict:
        """Get current bot status"""
        return {
            "symbol": self.symbol,
            "state": self.state.name,
            "bias": self.bias,
            "trade_active": self.trade_active,
            "liquidity_level": self.liquidity_level,
            "fvg_zone": self.fvg_zone,
            "last_reset": self.last_reset.isoformat(),
            "state_entry_time": self.state_entry_time.isoformat()
        }


# ================= EXAMPLE USAGE ================= #

if __name__ == "__main__":
    print("CRT + SMC Trading Bot initialized")
    print(f"Trading: {SYMBOLS}")
    print(f"Risk per trade: {RISK_PER_TRADE*100}%")
    print(f"Minimum R:R: 1:{MIN_RR}")
    print(f"Sessions: London {LONDON_SESSION}, NY {NY_SESSION} UTC")
    print("-" * 60)
    
    # Example: Create bot instance
    bot_xau = CRTSMCBot("XAUUSD")
    bot_eur = CRTSMCBot("EURUSD")
    
    # Example: Create sample data (you would get this from your broker/data feed)
    # This is just demonstration - replace with real data
    sample_candles = [
        Candle(2650.0 + i*0.1, 2651.0 + i*0.1, 2649.0 + i*0.1, 2650.5 + i*0.1)
        for i in range(220)
    ]
    
    htf_data = MarketData(sample_candles)
    exec_data = MarketData(sample_candles[-50:])
    
    # Process new candle
    signal = bot_xau.on_new_candle(htf_data, exec_data)
    
    if signal:
        print("Trade signal generated:", signal)
    else:
        print(f"Current status: {bot_xau.get_status()}")