from django.db import models

class StockTW(models.Model):
    symbol = models.CharField(max_length=20, primary_key=True)
    name = models.CharField(max_length=100, blank=True, null=True)
    market = models.CharField(max_length=20, blank=True, null=True)
    status = models.CharField(max_length=20, default='active')
    asset_type = models.CharField(max_length=30, default='stock')
    last_updated = models.DateTimeField(blank=True, null=True)

    class Meta:
        managed = False
        db_table = 'stocks_tw'
        verbose_name = 'Taiwan Stock'
        verbose_name_plural = 'Taiwan Stocks'

    def __str__(self):
        return f"{self.symbol} {self.name}"

class StockUS(models.Model):
    symbol = models.CharField(max_length=20, primary_key=True)
    name = models.CharField(max_length=100, blank=True, null=True)
    market = models.CharField(max_length=20, blank=True, null=True)
    cik = models.CharField(max_length=20, blank=True, null=True)
    status = models.CharField(max_length=20, default='active')
    asset_type = models.CharField(max_length=30, default='stock')
    last_updated = models.DateTimeField(blank=True, null=True)

    class Meta:
        managed = False
        db_table = 'stocks_us'
        verbose_name = 'US Stock'
        verbose_name_plural = 'US Stocks'

    def __str__(self):
        return f"{self.symbol} {self.name}"

class DailyPriceTW(models.Model):
    # Note: The underlying table 'stock_cost' likely has no single primary key.
    # We set 'number' as PK to satisfy Django, but be careful with queries.
    number = models.CharField(max_length=20, primary_key=True) 
    date = models.DateTimeField(db_column='Date')  # Field name made lowercase for Python style
    open = models.FloatField(db_column='Open', blank=True, null=True)
    high = models.FloatField(db_column='High', blank=True, null=True)
    low = models.FloatField(db_column='Low', blank=True, null=True)
    close = models.FloatField(db_column='Close', blank=True, null=True)
    volume = models.BigIntegerField(db_column='Volume', blank=True, null=True)

    class Meta:
        managed = False
        db_table = 'stock_cost'
        verbose_name = 'TW Daily Price'
        verbose_name_plural = 'TW Daily Prices'
        unique_together = (('number', 'date'),)

class DailyPriceUS(models.Model):
    # Same Note as TW
    number = models.CharField(max_length=20, primary_key=True)
    date = models.DateTimeField(db_column='Date')
    open = models.FloatField(db_column='Open', blank=True, null=True)
    high = models.FloatField(db_column='High', blank=True, null=True)
    low = models.FloatField(db_column='Low', blank=True, null=True)
    close = models.FloatField(db_column='Close', blank=True, null=True)
    volume = models.BigIntegerField(db_column='Volume', blank=True, null=True)

    class Meta:
        managed = False
        db_table = 'stock_cost_us'
        verbose_name = 'US Daily Price'
        verbose_name_plural = 'US Daily Prices'
        unique_together = (('number', 'date'),)

class MacroUS(models.Model):
    date = models.DateField(db_index=True)
    metric = models.CharField(max_length=50) # FEDFUNDS, CPIAUCSL, UNRATE, PAYEMS, US_10Y_BOND, US_AAA_BOND, US_CREDIT_SPREAD, US_CORE_PCE_YOY, US_EXPORT_PRICE_YOY, US_CD_3M, US_MANUFACTURING_ORDERS_YOY
    value = models.DecimalField(max_digits=18, decimal_places=4)
    last_updated = models.DateTimeField(auto_now=True)

    class Meta:
        managed = True
        db_table = 'macro_data_us'
        unique_together = ('date', 'metric')
        verbose_name = 'US Macro Data'
        verbose_name_plural = 'US Macro Data'

class MacroTW(models.Model):
    date = models.DateField(db_index=True)
    metric = models.CharField(max_length=50) # M1B_YOY, M2_YOY, CPI_YOY, TW_DISCOUNT_RATE, TW_OVERNIGHT_RATE, TW_CORE_CPI_YOY, TW_GDP_YOY, TW_UNRATE
    value = models.DecimalField(max_digits=18, decimal_places=4)
    last_updated = models.DateTimeField(auto_now=True)

    class Meta:
        managed = True
        db_table = 'macro_data_tw'
        unique_together = ('date', 'metric')
        verbose_name = 'TW Macro Data'
        verbose_name_plural = 'TW Macro Data'
